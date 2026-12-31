/**
 * PenTop — Main Studio Controller
 *
 * Includes:
 *  - Full Retina DPR canvas sizing (optical lens + ruled passage sheet)
 *  - Live CSS-variable canvas theming (Light & Dark mode sync)
 *  - Accessible inert drawer + focus management + touch-friendly horizon dragging
 *  - Camera-to-paper elevation angle compensation (1 / sin(theta))
 *  - Honest decoding state (skeleton shimmer while Neon reads; offline only as quiet baseline)
 *  - Direct Native-HD Click-to-Lock tracker + HD Edge RANSAC + Clip Replay + Gemini 4 Neon
 */

import { PlainPenVisionEngine } from './vision-engine.js';
import { DirectHdTipTracker } from './pen-pose-tracker.js';
import { PassageKinematicsRecorder } from './kinematics.js';
import { SyntheticPenSimulator } from './simulator.js';
import { LocalPassageRecognizer, decodePassageWithNeon } from './recognizer.js';
import { NeuralPassageRecognizer } from './neural-recognizer.js';
import { ExperimentLogger } from './experiment-log.js';
import {
  StereoCalibrator,
  StereoReconstructor,
  makeIntrinsics,
  captureBackgroundPatches,
  matchBackgroundPatches,
  solveRotationFromMatches,
  applyCameraBumpRotation,
  recoverClockDrift1D,
} from './stereo-engine.js';

const THEME_STORAGE_KEY = 'penTop_theme_v1';
const INTRINSICS_STORAGE_KEY = 'penTop_camIntrinsics_v1';
const RIG_STORAGE_KEY = 'pentop.rig.v1';
const API_HEADERS = { 'X-PenTop-Client': '1' };
const TAKE_VIDEO_BPS = 4000000;
const FT_PROMPT_STORAGE_KEY = 'penTop_ftPrompt_v1';
const FT_LETTER_STORAGE_KEY = 'penTop_ftLetterRow_v1';
const APP_VERSION = 'pentop-v6-stereo-2026-12-26';

// Curated 50-Prompt Personal Fine-Tuning Deck (40 Train + 10 Sealed Eval, 20-35 chars/line)
// Lines 1-20 alternate train / sealed eval, so stopping after any even number of lines leaves a balanced set, and a
// 20-line session holds all 10 sealed lines, every letter a-z, every digit and 5 words that are NOT in the word list
// (4% of the words, as in ordinary English text; otherwise the word list would know every answer).
// Lines 21-50 are all train. A line is sealed by its TEXT (same list in ml/finetune_personal.py), not by its position.
const PERSONAL_FT_PROMPTS = [
  // 1-20: first session (odd = train, even = sealed eval)
  'we should meet at the coffee shop',
  'the train arrives in ten minutes',
  'this morning felt quiet and calm',
  'my notebook sits flat on the desk',
  "we're going out if it doesn't rain",
  "we won't need extra time tonight",
  'meet marcus at costco after lunch',
  'check page 48 for chapter 9 notes',
  'nothing beats a good warm dinner',
  'green leaves cover the narrow path',
  "i'll call you back when i'm free",
  'bring three pens and some paper',
  'priya moved from oakland to tucson',
  'pack 120 boxes before 7 35 pm',
  "that's why they can't join us yet",
  'a gentle breeze blew across town',
  'flight 1975 leaves gate 6 soon',
  "it's hard to read messy scribbles",
  'jazz rhythm moves quickly',
  'six quick foxes jumped the fence',
  // 21-50: all train. 21-30 alternate everyday lines with digits and rare letters, so that a 30-line session trains on every digit and on x, j, q, z
  'the weather is really nice today',
  'room 402 opens at 8 30 am sharp',
  'their plan worked better than ours',
  'sixty hazy jokes vex lazy judges',
  'could you check the main schedule',
  'order 3849 cost 25 dollars total',
  'she finished writing the summary',
  'just pick five boxes',
  "don't forget to lock the front door",
  'call 867 5309 before 12 45 pm',
  'please send me the updated notes',
  'everything looks clear on the page',
  'another bright idea came through',
  "it's already past seven o'clock",
  'warm morning light hit the barn',
  'clean dark clouds drift past cold',
  'never under a vivid evening view',
  'ocean waves roll over cool sand',
  'little silver bells still chime',
  'gray fog clings to rocky peaks',
  'quick purple flags snap boldly',
  'both knobs turn back smoothly',
  'coffee cups clutter wooden tables',
  'running errands takes full effort',
  'sweet apples dropped off the tree',
  'hammer nails into sturdy boards',
  'soccer balls bounced across grass',
  'version 2026 fixed 14 small bugs',
  'zero extra quiz questions',
  'fix the broken valve next',
];
const normPromptText = (text) => String(text || '').trim().toLowerCase().replace(/\s+/g, ' ');
const PERSONAL_FT_SEALED = new Set([1, 3, 5, 7, 9, 11, 13, 15, 17, 19].map((i) => normPromptText(PERSONAL_FT_PROMPTS[i])));
const isSealedFtPrompt = (text) => PERSONAL_FT_SEALED.has(normPromptText(text));

// Letter sheet: shuffled single letters, a-z ten times and 0-9 five times each, about 13-20 seconds a row. Saved with set: 'letters',
// so that line tuning (ml/finetune_personal.py) leaves them out. The five test rows hold every letter twice and every digit once.
const LETTER_SHEET_ROWS = [
  's o t b u e k z d r q n p',
  'x h m v a w g y i c f j l',
  'w d e v g b l r k i z m u',
  'a p q s j n y o t x c h f',
  '5 9 1 2 6 4 0 7 3 8',
  'j w i l h x f y m v a g c',
  't p o r k u d z e q b n s',
  'w j b c p e q v n y d u l',
  'h x r s z o i t f m k g a',
  '7 5 6 4 9 2 0 1 8 3',
  'i f v t c s b a w j o r h',
  'm n z u e p q y x l k d g',
  'q u r g i v o c a h b l x',
  's m t d p e k w y z j f n',
  '5 3 0 8 4 1 9 6 7 2',
  'u z q g n x l y p k m d e',
  'f a j v b s t w i o c h r',
  'o q i n a s z c p w r b l',
  'm k y e t f d u x h j v g',
  '6 2 4 0 3 9 7 8 1 5',
  'x s w t g c o v k r l y i',
  'n j p h u d b m f z a q e',
  'd m i x w c k e t j u q h',
  'z n p f o g b l v y r s a',
  '0 4 7 6 1 8 5 9 3 2',
];
const LETTER_SHEET_TEST = new Set([1, 6, 11, 16, 24]);

const $ = (id) => document.getElementById(id);

class PenTopStudioApp {
  constructor() {
    this.procW = 320;
    this.procH = 240;
    this.vision = new PlainPenVisionEngine(this.procW, this.procH);
    this.directHd = new DirectHdTipTracker();
    this.kinematics = new PassageKinematicsRecorder();
    this.simulator = new SyntheticPenSimulator(320, 240);
    this.recognizer = new LocalPassageRecognizer();
    this.neuralRecognizer = new NeuralPassageRecognizer();
    this.logger = new ExperimentLogger();

    this.procCanvas = document.createElement('canvas');
    this.procCanvas.width = this.procW;
    this.procCanvas.height = this.procH;
    this.procCtx = this.procCanvas.getContext('2d', { willReadFrequently: true });

    this.hdPatchCanvas = document.createElement('canvas');
    this.hdPatchCanvas.width = 280;
    this.hdPatchCanvas.height = 260;
    this.hdPatchCtx = this.hdPatchCanvas.getContext('2d', { willReadFrequently: true });

    // Dual-Camera Stereo 3D (Cam 2: iPhone Continuity Camera over USB-C in Chrome)
    this.stereoEnabled = false;
    this.stereoDeviceId = '';
    this.stereoStream = null;
    this.stereoRunning = false;
    this.stereoLoopToken = 0;
    this.stereoStartToken = 0;
    this.cam2Worker = null;
    this.cam2WorkerTrack = null;
    this.cam2UseWorker = false;
    this.bgRefCam1 = null;
    this.bgRefCam2 = null;
    this.lastBumpCheckMs = 0;
    this.bgCanvas = null;
    this.bgCtx = null;
    this.stereoTracker = new DirectHdTipTracker();
    this.stereoCalibrator = null;
    this.stereoReconstructor = new StereoReconstructor();
    this.stereoCalibModel = null;
    this.lastStereoCalibModel = null;
    this.stereoCalibBackup = null;
    this.stereoBlindfoldRatio = 0.85;
    this.stereoDraggingHorizon = false;
    this.stereoFpsTimestamps = [];
    this.stereoMeasuredFps = 0;
    this.stereoFrames = []; // [page time, frames the browser has got from Cam 2 so far] of the last 2 s
    this.stereoDropPct = 0;
    this.stereoCameraFps = 0;
    this.stereoLastTelMs = 0;
    this.stereoLastTrack = null;
    this.lastStereoCam1Sample = null;
    this.lastStereoCam2Sample = null;
    this.lastStereoMissMm = null;
    this.stereoSegStartIdx = 0;
    this.stereoSegCam1 = [];
    this.stereoSegCam2 = [];
    this.cam1LockInfo = null;
    this.cam2LockInfo = null;
    this.stereoHdCanvas = document.createElement('canvas');
    this.stereoHdCanvas.width = 280;
    this.stereoHdCanvas.height = 260;
    this.stereoHdCtx = this.stereoHdCanvas.getContext('2d', { willReadFrequently: true });
    this.stereoCalib = {
      active: false,
      capturing: false,
      step: 0, // 0=wave(10s), 1=pivot(2s), 2=horiz(2s), 3=vert(2s)
      wave1: [],
      wave2: [],
      pivot1: [],
      pivot2: [],
      horiz1: [],
      horiz2: [],
      vert1: [],
      vert2: [],
    };

    this.maskCanvas = document.createElement('canvas');
    this.maskCanvas.width = this.procW;
    this.maskCanvas.height = this.procH;
    this.maskCtx = this.maskCanvas.getContext('2d');
    this.maskImgData = this.maskCtx.createImageData(this.procW, this.procH);

    // State
    this.source = 'webcam'; // 'webcam' | 'clip' | 'simulator'
    this.selectedDeviceId = '';
    this.stream = null;
    this.running = false;
    this.loopToken = 0; // Prevents duplicate concurrent tracking loops!
    this.cameraStartToken = 0; // Prevents double-click Start Webcam stream leak!
    this.decodeToken = 0; // Prevents stale in-flight Neon response from overwriting newer passage!
    this.lastVideoMediaTime = -1;
    this.lastPassageRenderMs = 0;
    this.lastTelemetryMs = 0;
    this.lastHasWriting = null;
    this.lensDirty = true;
    this.cachedCanvasTheme = null;
    this.clipObjectUrl = null;
    this.mediaRecorder = null;
    this.stereoMediaRecorder = null;
    this.discardNextClip = false;
    this.clipChunks = [];
    this.stereoClipChunks = [];
    this.clipRecStartMs = 0;
    this.clipRecTimer = null;
    this.take = null; // the take being filmed (see beginTake)
    this.sampleTakes = []; // finished takes of the current prompt
    this.calibRecord = null; // raw data and clips of the 3D calibration in use
    this.calibPending = null; // the same for a calibration still under way, or one that failed
    this.calibUploadJobs = []; // in-flight calibration step uploads awaited before saving a sample
    this.savingSample = false;
    this.activeTranscriptLines = null;
    this.activeWordPopover = null;
    this.micToken = 0;
    this._lastEndTakePromise = null;
    this.lastOpticalDrawMs = 0;
    this.lastStereoDrawMs = 0;

    // Scale- & translation-invariant 4-step calibration wizard state
    this.guidedCalib = {
      active: false,
      capturing: false,
      step: 0, // 0=horiz, 1=vert, 2=finger circles, 3=lift tap
      horizSamples: [],
      vertSamples: [],
      fingerSamples: [],
      liftSamples: [],
    };

    this.traceView = 'projected'; // 'projected' | 'raw' | 'ribbon'
    this.notebookPose = 'tilted'; // 'tilted' | 'flat'
    this.fpsTimestamps = [];
    this.measuredFps = 0;
    this.hudTrail = [];
    this.hatchPattern = null;
    this.showMask = true;
    this.showLever = true;
    this.showAirTrails = false;
    this.colorByTime = false;
    this.draggingHorizon = false;
    this.drawerOpen = false;
    this.lastFocusedBeforeDrawer = null;

    this.lastLocalResult = null;
    this.lastAiResult = null;
    this.ftPromptIdx = 0;
    this.ftSet = 'sentences'; // 'sentences' (the 50 prompts) | 'letters' (the letter sheet)
    this.filmingHudOpen = false;
    this.recStartPerfMs = null;
    this.savedCam1Label = '';
    this.savedCam2Label = '';
    this.savedWebcamBlindfoldRatio = 0.90;
    this.simPendingWrite = false;
    this.simAutoDecoded = false;

    this.initTheme();
    this.bindElements();
    this.bindEvents();
    this.initResizeObserver();
    this.syncInitialUI();
    this.renderExperimentLog();
    this.renderCustomTemplates();
    this.updateActionButtons();
    this.renderPassageCanvas();
  }

  readStorage(key) {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  writeStorage(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch {
      // Ignore storage quota or private-mode errors
    }
  }

  initTheme() {
    const saved = this.readStorage(THEME_STORAGE_KEY);
    // Default to Dark Intelligence Console (user can switch to Tactical Light anytime!)
    const theme = saved || 'dark';
    this.applyTheme(theme, false);
  }

  applyTheme(theme, persist = true) {
    document.documentElement.setAttribute('data-theme', theme);
    if (persist) this.writeStorage(THEME_STORAGE_KEY, theme);
    const isDark = theme === 'dark';
    $('iconSun')?.classList.toggle('hidden', !isDark);
    $('iconMoon')?.classList.toggle('hidden', isDark);
    this.cachedCanvasTheme = this.computeCanvasTheme();
    this.lensDirty = true;
    if (this.traceCanvas) this.renderPassageCanvas();
  }

  /**
   * Read live CSS theme custom properties (cached on theme change -> zero getComputedStyle in 60fps loop!).
   */
  getCanvasTheme() {
    if (!this.cachedCanvasTheme) this.cachedCanvasTheme = this.computeCanvasTheme();
    return this.cachedCanvasTheme;
  }

  computeCanvasTheme() {
    const styles = getComputedStyle(document.documentElement);
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const read = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
    return {
      isDark,
      bg: read('--canvas-bg', isDark ? '#181d22' : '#ffffff'),
      ink: read('--canvas-ink', isDark ? '#eef2f6' : '#151d24'),
      rule: read('--canvas-rule', isDark ? '#2c343d' : '#d8e0e6'),
      guide: read('--canvas-guide', isDark ? '#232a32' : '#edf1f4'),
      lineNum: read('--canvas-linenum', isDark ? '#8b98a6' : '#647280'),
      air: read('--canvas-air', isDark ? '#5a6672' : '#a4b0bc'),
      cursorDown: read('--primary', '#1f8a9c'),
      cursorUp: read('--accent', '#d85738'),
      headerInk: read('--ink', isDark ? '#eef2f6' : '#151d24'),
      blindfold: read('--canvas-blindfold', '#12151a'),
      blindfoldText: read('--canvas-blindfold-text', '#e2e8f0'),
      horizon: read('--canvas-horizon', '#e05c3e'),
      ray: read('--canvas-ray', '#40c4d6'),
    };
  }

  bindElements() {
    this.video = $('webcamVideo');
    this.clipVideo = $('clipVideo');
    this.lensFrame = $('lensFrame');
    this.opticalCanvas = $('opticalCanvas');
    this.opticalCtx = this.opticalCanvas.getContext('2d', { alpha: false });
    this.stereoVideo = $('stereoVideo');
    this.stereoLensFrame = $('stereoLensFrame');
    this.stereoCanvas = $('stereoCanvas');
    this.stereoCtx = this.stereoCanvas?.getContext('2d', { alpha: false }) || null;
    this.stereoEmptyOverlay = $('stereoEmptyOverlay');
    this.traceCanvas = $('traceCanvas');
    this.notebookScroll = $('notebookScroll');

    this.statusDot = $('statusDot');
    this.statusLabel = $('statusLabel');
    this.cameraEmptyOverlay = $('cameraEmptyOverlay');
    this.calibOverlay = $('calibOverlay');
    this.calibText = $('calibText');
    this.calibFill = $('calibFill');
    this.traceEmptyHint = $('traceEmptyHint');
    this.simControls = $('simControls');
    this.clipControls = $('clipControls');

    // Sync initial theme icons now that DOM is bound
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    $('iconSun').classList.toggle('hidden', !isDark);
    $('iconMoon').classList.toggle('hidden', isDark);
  }

  initResizeObserver() {
    if (typeof ResizeObserver === 'undefined') return;
    let rafId = 0;
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        this.resizeOpticalCanvas();
        this.resizeStereoCanvas();
        this.renderPassageCanvas();
      });
    });
    ro.observe(this.lensFrame);
    if (this.stereoLensFrame) ro.observe(this.stereoLensFrame);
    ro.observe(this.notebookScroll);
    this.resizeOpticalCanvas();
    this.resizeStereoCanvas();
  }

  resizeStereoCanvas() {
    if (!this.stereoLensFrame || !this.stereoCanvas) return;
    const rect = this.stereoLensFrame.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const bw = Math.round(rect.width * dpr);
    const bh = Math.round(rect.height * dpr);
    if (this.stereoCanvas.width !== bw || this.stereoCanvas.height !== bh) {
      this.stereoCanvas.width = bw;
      this.stereoCanvas.height = bh;
    }
    this.stereoLogicalW = rect.width;
    this.stereoLogicalH = rect.height;
    this.stereoDpr = dpr;
  }

  resizeOpticalCanvas() {
    const rect = this.lensFrame.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const bw = Math.round(rect.width * dpr);
    const bh = Math.round(rect.height * dpr);
    if (this.opticalCanvas.width !== bw || this.opticalCanvas.height !== bh) {
      this.opticalCanvas.width = bw;
      this.opticalCanvas.height = bh;
    }
    this.opticalLogicalW = rect.width;
    this.opticalLogicalH = rect.height;
    this.opticalDpr = dpr;
    this.lensDirty = true;
  }

  loadRigSettings() {
    try {
      const raw = this.readStorage(RIG_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : null;
      return parsed && typeof parsed === 'object' ? parsed : {};
    } catch {
      return {};
    }
  }

  saveRigSettings() {
    const penMm = Math.max(90, Math.min(200, Number($('inpStereoPenMm')?.value) || 140));
    const cam1Sel = $('selCameraDevice');
    const cam2Sel = $('selStereoCamera');
    const cam1Opt = cam1Sel && cam1Sel.selectedIndex > 0 ? cam1Sel.options[cam1Sel.selectedIndex]?.textContent : '';
    const cam2Opt = cam2Sel && cam2Sel.selectedIndex > 0 ? cam2Sel.options[cam2Sel.selectedIndex]?.textContent : '';
    const cam1Label = this.getCamLabelForSlot('cam1') || this.normalizeCamLabel(cam1Opt) || this.savedCam1Label || '';
    const cam2Label = this.getCamLabelForSlot('cam2') || this.normalizeCamLabel(cam2Opt) || this.savedCam2Label || '';
    if (cam1Label) this.savedCam1Label = cam1Label;
    if (cam2Label) this.savedCam2Label = cam2Label;
    const payload = {
      blindfoldRatio: Number((this.source === 'simulator' ? this.savedWebcamBlindfoldRatio : (this.vision.config.blindfoldRatio ?? 0.90)).toFixed(4)),
      stereoBlindfoldRatio: Number((this.stereoBlindfoldRatio ?? 0.85).toFixed(4)),
      stereoPenMm: penMm,
      notebookPose: this.notebookPose,
      useNeon: Boolean($('chkUseNeon')?.checked),
      cam1Label: this.savedCam1Label,
      cam2Label: this.savedCam2Label,
      ftSet: this.ftSet,
      ftPromptIdx: this.ftPromptIdx,
      filmingHudOpen: Boolean(this.filmingHudOpen),
    };
    this.writeStorage(RIG_STORAGE_KEY, JSON.stringify(payload));
  }

  setFilmingHud(open, persist = true) {
    this.filmingHudOpen = Boolean(open);
    $('filmingHud')?.classList.toggle('hidden', !this.filmingHudOpen);
    const btn = $('btnToggleFilmingHud');
    if (btn) {
      btn.setAttribute('aria-expanded', String(this.filmingHudOpen));
      btn.classList.toggle('active', this.filmingHudOpen);
    }
    if (persist) this.saveRigSettings();
  }

  updateFilmingHudTelemetry(s3d = null) {
    if (!this.filmingHudOpen) return;
    const timerEl = $('hudRecTimer');
    if (timerEl) {
      if (this.kinematics.recording && Number.isFinite(this.recStartPerfMs)) {
        const sec = Math.max(0, (performance.now() - this.recStartPerfMs) / 1000);
        timerEl.textContent = `${sec.toFixed(1)}s`;
        timerEl.classList.add('rec-active');
      } else {
        timerEl.classList.remove('rec-active');
        if (!this.kinematics.hasAnyWriting()) timerEl.textContent = '0.0s';
      }
    }
    const pill = $('hudInkStatus');
    const txt = $('hudInkText');
    if (!pill || !txt) return;
    if (s3d && s3d.valid) {
      if (s3d.zValid) {
        const zStr = `${s3d.zMm >= 0 ? '+' : ''}${s3d.zMm.toFixed(1)}mm`;
        txt.textContent = s3d.penDown ? `INK ${zStr}` : `UP ${zStr}`;
        pill.className = s3d.penDown ? 'hud-ink-pill ink-down' : 'hud-ink-pill ink-up';
      } else {
        txt.textContent = '1-CAM';
        pill.className = 'hud-ink-pill ink-warn';
      }
    } else if (this.stereoEnabled && this.stereoCalibModel && !this.stereoRunning) {
      txt.textContent = 'CAM2 OFF';
      pill.className = 'hud-ink-pill ink-warn';
    } else if (this.kinematics.recording) {
      txt.textContent = this.kinematics.isPenDown ? 'REC INK' : 'REC UP';
      pill.className = this.kinematics.isPenDown ? 'hud-ink-pill ink-down' : 'hud-ink-pill ink-up';
    } else if (!this.running) {
      txt.textContent = 'STANDBY';
      pill.className = 'hud-ink-pill';
    }
  }

  syncInitialUI() {
    const rig = this.loadRigSettings();
    const initBlindfold = Number.isFinite(rig.blindfoldRatio) ? Math.max(0.25, Math.min(0.98, rig.blindfoldRatio)) : 0.90;
    this.savedWebcamBlindfoldRatio = initBlindfold;
    this.vision.setConfig({ blindfoldRatio: initBlindfold });
    const bfPct = Math.round(initBlindfold * 100);
    $('rngBlindfold').value = String(bfPct);
    $('valBlindfold').textContent = `${bfPct}%`;

    if (Number.isFinite(rig.stereoBlindfoldRatio)) {
      this.stereoBlindfoldRatio = Math.max(0.25, Math.min(0.98, rig.stereoBlindfoldRatio));
    }
    if (Number.isFinite(rig.stereoPenMm) && $('inpStereoPenMm')) {
      $('inpStereoPenMm').value = String(Math.max(90, Math.min(200, Math.round(rig.stereoPenMm))));
    }
    if (typeof rig.cam1Label === 'string') this.savedCam1Label = rig.cam1Label;
    if (typeof rig.cam2Label === 'string') this.savedCam2Label = rig.cam2Label;
    if ($('chkUseNeon')) {
      $('chkUseNeon').checked = Boolean(rig.useNeon);
    }

    const angleInfo = this.kinematics.setCameraElevationDeg(45);
    this.updateAngleUI(angleInfo);
    const calLift = this.kinematics.calibration.model?.liftThresholdPx ?? 3.5;
    this.kinematics.setConfig({
      leverLengthPx: 48,
      mirrorX: true,
      invertY: false,
      penUpMode: 'hmm',
      liftThresholdPx: calLift,
    });
    if (rig.notebookPose === 'flat' || rig.notebookPose === 'tilted') {
      this.setNotebookPose(rig.notebookPose, false, false);
    }
    $('selPenUpMode').value = 'hmm';
    $('rngLiftThresh').value = String(calLift);
    $('valLiftThresh').textContent = `${calLift.toFixed(1)} px`;
    $('rngLever').value = '48';
    $('valLever').textContent = '48 px';

    fetch('/api/neon-status', { headers: API_HEADERS })
      .then((r) => r.json())
      .then((info) => {
        if (info.available) {
          $('neonStatusNote').textContent = 'Uses the agy CLI on this computer (read-only sandbox)';
        } else {
          this.disableNeon('Not available: the agy CLI is not installed. Using the local reader.');
        }
      })
      .catch(() => this.disableNeon('Start via node server.mjs to enable Neon'));

    // Lazy-load local ONNX Neural CTC Worker on demand so idle page uses ~0 MB WASM RAM!
    const note = $('neuralStatusNote');
    if (note) {
      note.textContent = 'Standby · Loads on demand (9.5 MB FP16)';
    }
    this.refreshPersonalSampleCount();
    const initSet = rig.ftSet === 'letters' ? 'letters' : 'sentences';
    this.ftSet = initSet;
    if ($('selFtSet')) $('selFtSet').value = initSet;
    if ($('selHudFtSet')) $('selHudFtSet').value = initSet;
    $('ftLettersHelp')?.classList.toggle('hidden', initSet !== 'letters');
    $('btnFtRow1')?.classList.toggle('hidden', initSet !== 'letters');
    const savedPromptIdx =
      Number.isFinite(rig.ftPromptIdx) && rig.ftSet === initSet
        ? rig.ftPromptIdx
        : this.readStorage(initSet === 'letters' ? FT_LETTER_STORAGE_KEY : FT_PROMPT_STORAGE_KEY);
    this.showFtPrompt(savedPromptIdx, false); // carry on where the last session stopped
    this.setFilmingHud(Boolean(rig.filmingHudOpen), false);
    this.initFilmingChecklist();
    this.updateCalibrationStatusUI();
  }

  initFilmingChecklist() {
    const STORAGE_KEY = 'pentop_filming_checklist_v1';
    const boxes = [...document.querySelectorAll('[data-film-check]')];
    if (!boxes.length) return;
    let saved = {};
    try {
      saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}') || {};
    } catch {
      saved = {};
    }
    const updateCount = () => {
      const done = boxes.filter((b) => b.checked).length;
      const el = $('filmingChecklistProgress');
      if (el) el.textContent = `${done}/${boxes.length}`;
    };
    const persist = () => {
      const next = {};
      for (const b of boxes) next[b.dataset.filmCheck] = b.checked;
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage quota errors
      }
      updateCount();
    };
    for (const b of boxes) {
      b.checked = Boolean(saved[b.dataset.filmCheck]);
      b.addEventListener('change', persist);
    }
    $('btnResetFilmChecklist')?.addEventListener('click', () => {
      for (const b of boxes) b.checked = false;
      persist();
      this.showToast('Filming checklist reset');
    });
    updateCount();
  }

  /** Switch to the local reader when Gemini can't be used on this computer. */
  disableNeon(reason) {
    $('chkUseNeon').checked = false;
    $('chkUseNeon').disabled = true;
    $('selNeonModel').disabled = true;
    $('neonStatusNote').textContent = reason;
  }

  updateNeuralStatusNote() {
    const note = $('neuralStatusNote');
    if (!note) return;
    if (this.neuralRecognizer.ready && this.neuralRecognizer.meta) {
      const m = this.neuralRecognizer.meta;
      const biTag = this.neuralRecognizer.bigramSize
        ? ` + ${(this.neuralRecognizer.bigramSize / 1000).toFixed(0)}k bigram`
        : '';
      const lexK = this.neuralRecognizer.lexiconSize
        ? `${(this.neuralRecognizer.lexiconSize / 1000).toFixed(1)}k words${biTag} + char 5-gram`
        : 'greedy';
      const featTag =
        m.inFeatures === 18 && String(m.version || '').includes('stereo')
          ? `18ch ${m.version}`
          : m.inFeatures === 12 && String(m.version || '').includes('stereo')
            ? `12ch ${m.version}`
            : m.inFeatures >= 19
              ? `19ch ${m.version || 'v4r'}`
              : m.inFeatures >= 11
                ? '11ch shaft'
                : '8ch';
      const mtTag = this.neuralRecognizer.crossOriginIsolated
        ? `${this.neuralRecognizer.threads}T MT-WASM`
        : 'WASM';
      note.textContent = `Ready · ${m.sizeMB} MB (${featTag}, ${mtTag}) · ${lexK}`;
    } else {
      note.textContent = 'Model not exported yet — using template fallback';
    }
  }

  ensureNeuralReady(mode = null) {
    const useNeural = $('chkUseNeuralCtc')?.checked !== false;
    const note = $('neuralStatusNote');
    if (!useNeural) return Promise.resolve(false);
    const reqMode = mode || (this.stereoEnabled && this.stereoCalibModel ? 'stereo' : 'mono');
    if (this.neuralRecognizer.ready && this.neuralRecognizer.activeMode === reqMode) return Promise.resolve(true);
    if (note) note.textContent = reqMode === 'stereo' ? 'Loading 3D Stereo ONNX Worker…' : 'Loading local FP16 ONNX Worker…';
    return this.neuralRecognizer.init({ loadLexicon: true, mode: reqMode }).then((ok) => {
      this.updateNeuralStatusNote();
      return ok;
    });
  }

  /**
   * Match processing buffer aspect ratio EXACTLY to ANY incoming video aspect ratio
   * (4:3, 16:10, 16:9, vertical phone) -> 0.0% aspect squash!
   */
  syncProcessingDimensions(srcW, srcH, exact = false) {
    if (!srcW || !srcH) return;
    const aspect = srcW / srcH;
    const targetW = exact
      ? srcW
      : aspect >= 1
        ? 384
        : Math.max(160, Math.round((320 * aspect) / 2) * 2);
    const targetH = exact
      ? srcH
      : aspect >= 1
        ? Math.max(120, Math.round((384 / aspect) / 2) * 2)
        : 320;
    if (targetW === this.procW && targetH === this.procH) return;

    this.procW = targetW;
    this.procH = targetH;
    this.procCanvas.width = targetW;
    this.procCanvas.height = targetH;
    this.maskCanvas.width = targetW;
    this.maskCanvas.height = targetH;
    this.maskImgData = this.maskCtx.createImageData(targetW, targetH);
    this.vision.resize(targetW, targetH);
  }

  updateCalibrationStatusUI() {
    const cal = this.kinematics.calibration;
    if (cal.isCalibrated) {
      const m = cal.model;
      $('calibMatrixStatus').textContent = `Calibrated · L=${Math.round(m.leverNorm * 320)}px · Lift ${m.liftThresholdPx}px`;
      $('btnResetGuidedCalib').classList.remove('hidden');
    } else {
      $('calibMatrixStatus').textContent = 'Not calibrated';
      $('btnResetGuidedCalib').classList.add('hidden');
    }
  }

  updateAngleUI({ deg, yGain, verticalSignalPct, quality }) {
    $('rngCameraAngle').value = String(deg);
    $('valCameraAngle').textContent = `${deg}° · ${verticalSignalPct}% vertical`;
    $('rngYGain').value = String(yGain);
    $('valYGain').textContent = `${yGain.toFixed(2)}×`;
    const advice =
      quality === 'Optimal'
        ? `Optimal angle (${verticalSignalPct}% vertical stroke signal) — vertical stretch set to ${yGain.toFixed(2)}×.`
        : quality === 'Good'
          ? `Good angle (${verticalSignalPct}% vertical signal) — auto-sets vertical stretch to ${yGain.toFixed(2)}×. Tilting closer to 55°–65° improves legibility further.`
          : `Too flat (${verticalSignalPct}% vertical signal) — up/down strokes shrink into depth. Prop your notebook up or raise the camera toward 45°–60°.`;
    $('angleAdvice').textContent = advice;
  }

  updateActionButtons(force = false) {
    const hasWriting = this.kinematics.hasAnyWriting();
    if (!force && hasWriting === this.lastHasWriting) return;
    this.lastHasWriting = hasWriting;
    $('btnClear').disabled = !hasWriting || this.savingSample;
    $('btnReadPassage').disabled = !hasWriting;
    $('btnCopySheet').disabled = !hasWriting;
    $('btnDownloadSheet').disabled = !hasWriting;
  }

  bindEvents() {
    // Theme toggle
    $('btnThemeToggle').addEventListener('click', () => {
      const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      this.applyTheme(next, true);
    });

    // Source switch
    $('btnSourceWebcam').addEventListener('click', () => this.switchSource('webcam'));
    $('btnSourceClip').addEventListener('click', () => this.switchSource('clip'));
    $('btnSourceSim').addEventListener('click', () => this.switchSource('simulator'));

    // Dual-Camera Stereo 3D Controls & 12-Second Calibration Wizard
    $('btnToggleFilmingHud')?.addEventListener('click', () => this.setFilmingHud(!this.filmingHudOpen));
    $('btnCloseFilmingHud')?.addEventListener('click', () => this.setFilmingHud(false));
    $('btnToggleStereo')?.addEventListener('click', () => this.toggleStereoMode());
    $('selStereoCamera')?.addEventListener('change', (e) => {
      this.stereoDeviceId = e.target.value;
      const sel = e.target;
      const lbl = sel.selectedIndex > 0 ? this.normalizeCamLabel(sel.options[sel.selectedIndex]?.textContent) : '';
      if (lbl) this.savedCam2Label = lbl;
      this.saveRigSettings();
      e.target.blur();
      if (this.stereoRunning) this.startStereoCamera();
    });
    $('inpStereoPenMm')?.addEventListener('change', () => this.saveRigSettings());
    $('chkUseNeon')?.addEventListener('change', () => this.saveRigSettings());
    $('btnRefreshStereoCams')?.addEventListener('click', async () => {
      await this.refreshCameraList();
      this.showToast('Refreshed camera list');
    });
    $('btnStartStereoCam')?.addEventListener('click', () => this.startStereoCamera());
    $('btnStopStereoCam')?.addEventListener('click', () => this.stopStereoCamera());
    $('btnUnlockStereo')?.addEventListener('click', () => {
      this.stereoTracker.unlock();
      this.cam2Worker?.postMessage({ type: 'unlock' });
      this.lastStereoCam1Sample = null;
      this.lastStereoCam2Sample = null;
      this.lastStereoMissMm = null;
      this.cam2LockInfo = null;
      $('btnUnlockStereo')?.classList.add('hidden');
      this.showToast('Cam 2 unlocked — click pen top on Cam 2 to lock');
    });
    $('btnStereoCalibStart')?.addEventListener('click', () => this.startStereoCalibWizard());
    $('btnStereoRecalibQuick')?.addEventListener('click', () => this.startStereoCalibWizard());
    $('btnStereoCalibReset')?.addEventListener('click', () => this.resetStereoCalibration());
    $('btnStereoStepAction')?.addEventListener('click', () => this.advanceStereoCalibStep());
    $('btnStereoStepCancel')?.addEventListener('click', () => this.cancelStereoCalibWizard());

    if (this.stereoCanvas) {
      const isNearStereoHorizon = (e) => {
        const rect = this.stereoCanvas.getBoundingClientRect();
        const yNorm = (e.clientY - rect.top) / rect.height;
        return Math.abs(yNorm - this.stereoBlindfoldRatio) < 0.055;
      };
      this.stereoCanvas.addEventListener('pointerdown', (e) => {
        if (!this.stereoRunning) return;
        const rect = this.stereoCanvas.getBoundingClientRect();
        const xNorm = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / rect.width));
        const yNorm = Math.max(0.01, Math.min(0.99, (e.clientY - rect.top) / rect.height));
        if (isNearStereoHorizon(e)) {
          this.stereoDraggingHorizon = true;
          this.stereoCanvas.setPointerCapture?.(e.pointerId);
          e.preventDefault();
          return;
        }
        if (yNorm < this.stereoBlindfoldRatio - 0.02) {
          const locked = this.lockPen(this.stereoTracker, xNorm, yNorm, this.stereoBlindfoldRatio, (req) => this.sampleStereoHdPatch(req));
          if (locked) {
            if (locked.sameSpot && this.cam2LockInfo) this.cam2LockInfo.clickedAgainAt = new Date().toISOString(); // the picture of the first click stays: it is the spot in use
            else this.cam2LockInfo = {
              normX: Number(xNorm.toFixed(4)),
              normY: Number(yNorm.toFixed(4)),
              blindfoldRatio: Number(this.stereoBlindfoldRatio.toFixed(4)),
              hdW: this.stereoVideo?.videoWidth || null,
              hdH: this.stereoVideo?.videoHeight || null,
              angleDeg: Number((locked.angleDeg ?? 0).toFixed(2)),
              lockedAt: new Date().toISOString(),
              view: this.lockPicture(this.stereoVideo, xNorm, yNorm, this.stereoBlindfoldRatio),
            };
            $('btnUnlockStereo')?.classList.remove('hidden');
            this.syncStereoTrackerToWorker();
            this.showToast(this.lockMessage('Cam 2 locked', locked), 6000);
            // Lock AF/AE/AWB 350 ms after click-to-lock while pen is at working distance
            const tok2 = this.stereoStartToken;
            setTimeout(() => this.lockTrackAutoControls(this.stereoStream, () => tok2 === this.stereoStartToken), 350);
          } else {
            this.cam2Worker?.postMessage({ type: 'unlock' });
            this.lastStereoCam2Sample = null;
            this.lastStereoMissMm = null;
            this.cam2LockInfo = null;
            $('btnUnlockStereo')?.classList.add('hidden');
            this.showToast('Click directly on the top of your pen barrel in Cam 2.');
          }
        }
      });
      this.stereoCanvas.addEventListener('pointermove', (e) => {
        const rect = this.stereoCanvas.getBoundingClientRect();
        if (this.stereoDraggingHorizon) {
          const yNorm = Math.max(0.25, Math.min(0.98, (e.clientY - rect.top) / rect.height));
          this.stereoBlindfoldRatio = yNorm;
          this.cam2Worker?.postMessage({ type: 'config', blindfoldRatio: yNorm });
          e.preventDefault();
          return;
        }
        if (isNearStereoHorizon(e)) this.stereoCanvas.style.cursor = 'ns-resize';
        else if ((e.clientY - rect.top) / rect.height < this.stereoBlindfoldRatio) this.stereoCanvas.style.cursor = 'crosshair';
        else this.stereoCanvas.style.cursor = 'default';
      });
      this.stereoCanvas.addEventListener('pointerup', () => {
        if (this.stereoDraggingHorizon) this.saveRigSettings();
        this.stereoDraggingHorizon = false;
      });
      this.stereoCanvas.addEventListener('pointercancel', () => { this.stereoDraggingHorizon = false; });
    }

    // Clip controls
    $('btnSaveClip').addEventListener('click', () => this.toggleRawClipRecording());
    $('selSavedClip').addEventListener('change', (e) => {
      if (e.target.value) this.loadClipUrl(e.target.value);
    });
    $('inpClipFile').addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      if (this.clipObjectUrl) URL.revokeObjectURL(this.clipObjectUrl);
      this.clipObjectUrl = URL.createObjectURL(file);
      this.loadClipUrl(this.clipObjectUrl, file.name);
    });
    $('btnClipPlayPause').addEventListener('click', () => this.toggleClipPlayback());
    $('btnClipRestart').addEventListener('click', () => {
      this.kinematics.insertBreak();
      this.clipVideo.currentTime = 0;
      this.clipVideo.play().catch(() => {});
      $('btnClipPlayPause').textContent = 'Pause';
    });
    this.clipVideo.addEventListener('seeking', () => {
      this.kinematics.insertBreak();
      this.lastVideoMediaTime = -1;
      this.lensDirty = true;
    });
    $('chkClipLoop').addEventListener('change', (e) => {
      this.clipVideo.loop = e.target.checked;
    });

    // Drawer open / close with inert + focus restoration
    $('btnOpenDrawer').addEventListener('click', () => this.setDrawer(true));
    $('btnCloseDrawer').addEventListener('click', () => this.setDrawer(false));
    $('drawerBackdrop').addEventListener('click', () => this.setDrawer(false));

    document.querySelectorAll('[data-dtab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-dtab]').forEach((b) => {
          b.classList.remove('active');
          b.setAttribute('aria-selected', 'false');
        });
        document.querySelectorAll('.dtab-pane').forEach((p) => p.classList.remove('active'));
        btn.classList.add('active');
        btn.setAttribute('aria-selected', 'true');
        $(`dtab-${btn.dataset.dtab}`).classList.add('active');
      });
    });

    // Camera / Simulator triggers
    $('btnStartCamera').addEventListener('click', () => this.toggleActiveSource());
    $('btnEmptyStartCam').addEventListener('click', () => {
      if (this.source !== 'webcam') this.switchSource('webcam');
      this.startWebcam();
    });
    $('btnEmptyStartSim').addEventListener('click', () => {
      this.switchSource('simulator');
      this.runSimulatedPassage();
    });

    $('btnSimRun').addEventListener('click', () => this.runSimulatedPassage());
    document.querySelectorAll('[data-sim-passage]').forEach((btn) => {
      btn.addEventListener('click', () => {
        $('simPassageInput').value = btn.dataset.simPassage;
        this.runSimulatedPassage();
      });
    });

    // Core actions
    $('btnCalibrate').addEventListener('click', () => this.startCalibration());
    $('btnUnlockTarget').addEventListener('click', () => {
      this.directHd.unlock();
      this.vision.unlockTarget();
      this.clearCam2Prior();
      this.lastStereoCam1Sample = null;
      this.lastStereoCam2Sample = null;
      this.lastStereoMissMm = null;
      this.cam1LockInfo = null;
      this.lensDirty = true;
      this.updateLockUI();
      this.showToast('Target unlocked');
    });
    $('btnRecord').addEventListener('click', () => this.toggleRecording());
    $('btnNewLine').addEventListener('click', () => this.handleNewLine(true));
    $('btnClear').addEventListener('click', () => this.clearPassage());

    // Read & Export
    $('btnReadPassage').addEventListener('click', () => this.readPassage());
    $('btnCopyText')?.addEventListener('click', async () => {
      const txt = this.getCurrentTranscriptText();
      if (!txt || $('transcriptOutput')?.classList.contains('transcript-placeholder')) return;
      try {
        await navigator.clipboard.writeText(txt);
        this.showToast('Copied decoded transcript');
      } catch {
        this.showToast('Clipboard copy unavailable');
      }
    });
    $('btnSendCorrectedToFt')?.addEventListener('click', () => {
      const txt = this.getCurrentTranscriptText().replace(/\s+/g, ' ').trim().toLowerCase();
      if (!txt) return;
      if ($('inpFtPrompt')) $('inpFtPrompt').value = txt;
      if ($('inpHudFtPrompt')) $('inpHudFtPrompt').value = txt;
      if (this.filmingHudOpen) $('inpHudFtPrompt')?.focus();
      else $('inpFtPrompt')?.focus();
      this.showToast('Loaded corrected text into Fine-Tuning Deck prompt');
    });
    document.addEventListener('click', (e) => {
      if (!this.activeWordPopover) return;
      const pop = $('wordPickerPopover');
      if (pop && !pop.contains(e.target) && !e.target.closest?.('.word-tok')) {
        this.closeWordPicker();
      }
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.activeWordPopover) this.closeWordPicker();
    });
    $('btnCopySheet').addEventListener('click', () => this.copySheetToClipboard());
    $('btnDownloadSheet').addEventListener('click', () => this.downloadSheet());

    // Passage Sheet view mode
    document.querySelectorAll('[data-view]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-view]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.traceView = btn.dataset.view;
        this.renderPassageCanvas();
      });
    });
    $('chkAirTrails').addEventListener('change', (e) => {
      this.showAirTrails = e.target.checked;
      this.renderPassageCanvas();
    });

    // Touch-safe horizon dragging + Click-to-Lock on #opticalCanvas
    const updateHorizonFromEvent = (clientY) => {
      const rect = this.opticalCanvas.getBoundingClientRect();
      const ratio = Math.max(0.25, Math.min(0.98, (clientY - rect.top) / rect.height));
      this.vision.setConfig({ blindfoldRatio: ratio });
      if (this.source !== 'simulator') this.savedWebcamBlindfoldRatio = ratio;
      this.lensDirty = true;
      const pct = Math.round(ratio * 100);
      $('rngBlindfold').value = String(pct);
      $('valBlindfold').textContent = `${pct}%`;
    };

    const isNearHorizon = (e) => {
      const rect = this.opticalCanvas.getBoundingClientRect();
      const horizonClientY = rect.top + this.vision.config.blindfoldRatio * rect.height;
      const tol = e.pointerType === 'touch' ? 28 : 16;
      return Math.abs(e.clientY - horizonClientY) <= tol;
    };

    this.opticalCanvas.addEventListener('pointerdown', (e) => {
      if (!this.running) return;
      e.preventDefault();
      const rect = this.opticalCanvas.getBoundingClientRect();
      if (isNearHorizon(e)) {
        this.draggingHorizon = true;
        this.opticalCanvas.setPointerCapture(e.pointerId);
        updateHorizonFromEvent(e.clientY);
        return;
      }
      const normX = (e.clientX - rect.left) / rect.width;
      const normY = (e.clientY - rect.top) / rect.height;
      if (normY < this.vision.config.blindfoldRatio - 0.01) {
        const hdSampler = this.getActiveHdSampler();
        const directLock = this.lockPen(this.directHd, normX, normY, this.vision.config.blindfoldRatio, hdSampler);
        if (directLock) {
          if (directLock.sameSpot && this.cam1LockInfo) this.cam1LockInfo.clickedAgainAt = new Date().toISOString();
          else this.cam1LockInfo = {
            normX: Number(normX.toFixed(4)),
            normY: Number(normY.toFixed(4)),
            blindfoldRatio: Number(this.vision.config.blindfoldRatio.toFixed(4)),
            hdW: this.video?.videoWidth || this.clipVideo?.videoWidth || null,
            hdH: this.video?.videoHeight || this.clipVideo?.videoHeight || null,
            angleDeg: Number((directLock.angleDeg ?? 0).toFixed(2)),
            lockedAt: new Date().toISOString(),
            view: this.lockPicture(this.source === 'clip' ? this.clipVideo : this.video, normX, normY, this.vision.config.blindfoldRatio),
          };
          this.vision.unlockTarget();
          this.lensDirty = true;
          this.updateLockUI();
          this.showToast(this.lockMessage('Locked', directLock), 6000);
          // Lock AF/AE/AWB 350 ms after click-to-lock while pen is at working distance
          if (this.source === 'webcam' && this.stream) {
            const tok1 = this.cameraStartToken;
            setTimeout(() => this.lockTrackAutoControls(this.stream, () => tok1 === this.cameraStartToken), 350);
          }
        } else if (this.stereoEnabled) {
          this.clearCam2Prior();
          this.lastStereoCam1Sample = null;
          this.lastStereoMissMm = null;
          this.cam1LockInfo = null;
          this.lensDirty = true;
          this.updateLockUI();
          this.showToast('Click directly on the top of your pen barrel in Cam 1 (Stereo requires HD barrel lock).');
        } else {
          this.clearCam2Prior();
          this.vision.lockTargetAtNormalized(normX, normY);
          this.updateLockUI();
          this.showToast('Locked onto pen top');
        }
      }
    });

    this.opticalCanvas.addEventListener('pointermove', (e) => {
      if (this.draggingHorizon) {
        e.preventDefault();
        updateHorizonFromEvent(e.clientY);
        return;
      }
      if (!this.running || e.pointerType === 'touch') return;
      const rect = this.opticalCanvas.getBoundingClientRect();
      if (isNearHorizon(e)) {
        this.opticalCanvas.style.cursor = 'ns-resize';
      } else if ((e.clientY - rect.top) / rect.height < this.vision.config.blindfoldRatio) {
        this.opticalCanvas.style.cursor = 'crosshair';
      } else {
        this.opticalCanvas.style.cursor = 'default';
      }
    });

    this.opticalCanvas.addEventListener('pointerup', () => {
      if (this.draggingHorizon) this.saveRigSettings();
      this.draggingHorizon = false;
    });
    this.opticalCanvas.addEventListener('pointercancel', () => {
      this.draggingHorizon = false;
    });

    // Settings Controls
    $('selCameraDevice').addEventListener('change', (e) => {
      this.selectedDeviceId = e.target.value;
      const sel = e.target;
      const lbl = sel.selectedIndex > 0 ? this.normalizeCamLabel(sel.options[sel.selectedIndex]?.textContent) : '';
      if (lbl) this.savedCam1Label = lbl;
      this.saveRigSettings();
      e.target.blur();
      if (this.source === 'webcam' && this.running) {
        this.stopCurrentSource();
        this.startWebcam();
      }
    });
    $('rngCameraAngle').addEventListener('input', (e) => {
      const info = this.kinematics.setCameraElevationDeg(Number(e.target.value));
      this.updateAngleUI(info);
    });
    $('chkHdRansac').addEventListener('change', (e) => {
      this.vision.setConfig({ enableHdRansac: e.target.checked });
    });
    $('selVisionMode').addEventListener('change', (e) => {
      this.vision.setConfig({ mode: e.target.value });
    });
    $('rngSensitivity').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      $('valSensitivity').textContent = String(v);
      this.vision.setConfig({ sensitivity: v });
    });
    $('rngBlindfold').addEventListener('input', (e) => {
      const pct = Number(e.target.value);
      $('valBlindfold').textContent = `${pct}%`;
      this.vision.setConfig({ blindfoldRatio: pct / 100 });
      if (this.source !== 'simulator') this.savedWebcamBlindfoldRatio = pct / 100;
    });
    $('rngBlindfold').addEventListener('change', () => this.saveRigSettings());
    $('rngSmoothing').addEventListener('input', (e) => {
      const pct = Number(e.target.value);
      $('valSmoothing').textContent = `${pct}%`;
      this.vision.setConfig({ smoothing: pct / 100 });
      this.directHd.setSmoothing(pct / 100);
      this.stereoTracker.setSmoothing(pct / 100);
      this.cam2Worker?.postMessage({ type: 'config', smoothing: pct / 100 });
    });
    $('selIntrinsicsCam')?.addEventListener('change', () => this.refreshIntrinsicsUI());
    $('btnSaveIntrinsics')?.addEventListener('click', () => this.saveIntrinsicsFromUI());
    $('btnResetIntrinsics')?.addEventListener('click', () => this.resetIntrinsicsFromUI());
    this.refreshIntrinsicsUI();
    $('chkShowMask').addEventListener('change', (e) => {
      this.showMask = e.target.checked;
    });
    $('chkShowLever').addEventListener('change', (e) => {
      this.showLever = e.target.checked;
    });
    $('chkTimeColor').addEventListener('change', (e) => {
      this.colorByTime = e.target.checked;
      this.renderPassageCanvas();
    });
    $('rngLever').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      $('valLever').textContent = `${v} px`;
      this.kinematics.setConfig({ leverLengthPx: v });
    });
    $('rngYGain').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      $('valYGain').textContent = `${v.toFixed(2)}×`;
      this.kinematics.setConfig({ yGain: v });
    });
    $('chkMirrorX').addEventListener('change', (e) => {
      this.kinematics.setConfig({ mirrorX: e.target.checked });
    });
    $('chkInvertY').addEventListener('change', (e) => {
      const inv = e.target.checked;
      this.notebookPose = inv ? 'flat' : 'tilted';
      $('btnPoseTilted')?.classList.toggle('active', !inv);
      $('btnPoseFlat')?.classList.toggle('active', inv);
      this.kinematics.setConfig({ invertY: inv });
      this.renderPassageCanvas();
    });
    $('btnPoseTilted')?.addEventListener('click', () => this.setNotebookPose('tilted', true));
    $('btnPoseFlat')?.addEventListener('click', () => this.setNotebookPose('flat', true));
    $('chkAutoWrap').addEventListener('change', (e) => {
      this.kinematics.setConfig({ autoLineWrap: e.target.checked });
    });
    $('chkDeskew').addEventListener('change', (e) => {
      this.kinematics.setConfig({ deskewLines: e.target.checked });
      this.renderPassageCanvas();
    });
    $('selPenUpMode').addEventListener('change', (e) => {
      this.kinematics.setConfig({ penUpMode: e.target.value });
      this.renderPassageCanvas();
    });
    $('rngLiftThresh').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      $('valLiftThresh').textContent = `${v.toFixed(1)} px`;
      this.kinematics.setConfig({ liftThresholdPx: v });
    });

    // Scale- & translation-invariant 4-step calibration wizard
    const GUIDED_PROMPTS = [
      'Step 1/4: Draw a horizontal line left -> right (anywhere on paper)',
      'Step 2/4: Draw a vertical line top -> bottom (same length)',
      'Step 3/4: Plant your wrist still and draw 3 small circles with ONLY your fingers',
      'Step 4/4: Tap paper, lift pen ~1 cm, and tap paper again',
    ];
    $('btnStartGuidedCalib').addEventListener('click', () => {
      if (!this.running) {
        this.showToast('Start your camera (and lock onto your pen top) first.');
        return;
      }
      this.guidedCalib = {
        active: true,
        capturing: false,
        step: 0,
        horizSamples: [],
        vertSamples: [],
        fingerSamples: [],
        liftSamples: [],
      };
      $('guidedCalibBox').classList.remove('hidden');
      $('guidedCalibPrompt').textContent = GUIDED_PROMPTS[0];
      $('btnGuidedAction').textContent = 'Start Step 1';
    });
    $('btnGuidedCancel').addEventListener('click', () => {
      this.guidedCalib.active = false;
      this.guidedCalib.capturing = false;
      this.kinematics.stopCalibrationCapture();
      $('guidedCalibBox').classList.add('hidden');
    });
    $('btnGuidedAction').addEventListener('click', () => {
      const g = this.guidedCalib;
      if (!g.active) return;
      if (!g.capturing) {
        g.capturing = true;
        this.kinematics.startCalibrationCapture();
        $('btnGuidedAction').textContent = 'Finish Step';
        this.showToast('Recording calibration step… click Finish Step when done');
      } else {
        g.capturing = false;
        const captured = this.kinematics.stopCalibrationCapture();
        if (g.step === 0) g.horizSamples = captured;
        else if (g.step === 1) g.vertSamples = captured;
        else if (g.step === 2) g.fingerSamples = captured;
        else g.liftSamples = captured;

        if (g.step < 3) {
          g.step++;
          $('guidedCalibPrompt').textContent = GUIDED_PROMPTS[g.step];
          $('btnGuidedAction').textContent = `Start Step ${g.step + 1}`;
        } else {
          const fit = this.kinematics.calibration.fitFromGuidedSteps(g);
          g.active = false;
          $('guidedCalibBox').classList.add('hidden');
          if (fit) {
            const calLeverPx = Math.max(0, Math.min(220, Math.round((fit.leverNorm || 0) * 320)));
            this.kinematics.setConfig({
              liftThresholdPx: fit.liftThresholdPx,
              leverLengthPx: calLeverPx,
            });
            $('rngLiftThresh').value = String(fit.liftThresholdPx);
            $('valLiftThresh').textContent = `${fit.liftThresholdPx.toFixed(1)} px`;
            $('rngLever').value = String(calLeverPx);
            $('valLever').textContent = `${calLeverPx} px`;
            this.kinematics.invalidateCache();
            this.updateCalibrationStatusUI();
            this.showToast(`Calibrated! L=${calLeverPx}px · Stretch ${fit.aspectStretch}× · Lift ${fit.liftThresholdPx}px`);
            this.renderPassageCanvas();
          } else {
            this.showToast('Not enough distinct pen movement — lock onto pen top and retry.');
          }
        }
      }
    });
    $('btnResetGuidedCalib').addEventListener('click', () => {
      this.kinematics.calibration.reset();
      this.kinematics.invalidateCache();
      this.updateCalibrationStatusUI();
      this.renderPassageCanvas();
      this.showToast('Desk calibration reset');
    });

    // Personal Fine-Tuning Deck (Drawer + Non-Modal Filming HUD mirror)
    $('btnFtPrevPrompt')?.addEventListener('click', () => this.showFtPrompt(this.ftPromptIdx - 1));
    $('btnFtNextPrompt')?.addEventListener('click', () => this.advanceFtPrompt());
    $('btnFtRow1')?.addEventListener('click', () => this.showFtPrompt(0));
    $('selFtSet')?.addEventListener('change', (e) => {
      this.chooseFtSet(e.target.value);
      e.target.blur();
    });
    $('btnFtSaveSample')?.addEventListener('click', () => this.savePersonalTrainingSample());
    $('inpFtPrompt')?.addEventListener('input', (e) => {
      if ($('inpHudFtPrompt')) $('inpHudFtPrompt').value = e.target.value;
    });
    $('btnHudFtPrev')?.addEventListener('click', () => this.showFtPrompt(this.ftPromptIdx - 1));
    $('btnHudFtNext')?.addEventListener('click', () => this.advanceFtPrompt());
    $('selHudFtSet')?.addEventListener('change', (e) => {
      this.chooseFtSet(e.target.value);
      e.target.blur();
    });
    $('btnHudFtSave')?.addEventListener('click', () => this.savePersonalTrainingSample());
    $('inpHudFtPrompt')?.addEventListener('input', (e) => {
      if ($('inpFtPrompt')) $('inpFtPrompt').value = e.target.value;
    });

    // Trainer & Log
    $('chkUseNeuralCtc')?.addEventListener('change', (e) => {
      if (!e.target.checked) {
        this.neuralRecognizer.dispose();
        const note = $('neuralStatusNote');
        if (note) note.textContent = 'Disabled (Worker unloaded to save RAM)';
      } else {
        this.ensureNeuralReady();
      }
    });
    $('chkDeepRead')?.addEventListener('change', (e) => {
      this.neuralRecognizer.deepRead = e.target.checked;
    });
    $('chkUseBothModels')?.addEventListener('change', (e) => {
      this.neuralRecognizer.setUseBothModels?.(e.target.checked) ?? (this.neuralRecognizer.useBothModels = e.target.checked);
    });
    for (const id of ['chkFtSaveVideo', 'chkFtSaveSound']) $(id)?.addEventListener('change', () => {
      $('chkFtSaveSound').disabled = !$('chkFtSaveVideo').checked;
      if (!this.wantsSound() && !this.take?.sound) this.closeMic();
    });
    $('chkUseLexicon').addEventListener('change', (e) => {
      this.recognizer.useLexicon = e.target.checked;
      this.neuralRecognizer.useLexicon = e.target.checked;
    });
    $('btnTrainSave').addEventListener('click', () => {
      const label = $('inpTrainLabel').value.trim();
      const strokes = this.kinematics.getAllStrokes('projected');
      if (!label) return this.showToast('Enter a letter label first.');
      if (strokes.length === 0) return this.showToast('Record a letter first.');
      if (this.recognizer.addCustomTemplate(label, strokes)) {
        $('inpTrainLabel').value = '';
        this.renderCustomTemplates();
        this.showToast(`Saved "${label.toUpperCase()}"`);
      }
    });
    $('btnClearTemplates').addEventListener('click', () => {
      this.recognizer.clearCustomTemplates();
      this.renderCustomTemplates();
      this.showToast('Saved letters cleared');
    });
    $('btnToggleTruth').addEventListener('click', () => {
      const inp = $('secretTruthInput');
      const hidden = inp.type === 'password';
      inp.type = hidden ? 'text' : 'password';
      $('btnToggleTruth').textContent = hidden ? 'Hide' : 'Show';
    });
    $('btnLogTrial').addEventListener('click', () => this.logCurrentTrial());
    $('btnExportCsv').addEventListener('click', () => this.exportCsv());
    $('btnClearLog').addEventListener('click', () => {
      this.logger.clearAll();
      this.renderExperimentLog();
      this.showToast('Log cleared');
    });

    // Keyboard shortcuts (ignore Cmd/Ctrl/Alt combos AND key-hold auto-repeats!)
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.drawerOpen) {
        this.setDrawer(false);
        return;
      }
      if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
      const activeEl = document.activeElement;
      const tag = activeEl?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.code === 'Space') {
        if (this.stereoCalib.active) {
          e.preventDefault();
          this.advanceStereoCalibStep();
          return;
        }
        if (this.kinematics.config.penUpMode === 'spacebar') {
          e.preventDefault();
          this.kinematics.spacebarDown = true;
          return;
        }
      }
      if (this.savingSample || this.stereoCalib.capturing) return;

      if (e.key === 'Enter' && this.kinematics.recording) {
        if (tag === 'BUTTON' || tag === 'A' || tag === 'SUMMARY' || activeEl?.closest?.('button, a, summary')) return;
        e.preventDefault();
        this.handleNewLine(false);
      } else if (e.key === 'r' || e.key === 'R') {
        if (!$('btnRecord').disabled) this.toggleRecording();
      } else if (e.key === 'c' || e.key === 'C') {
        if (!$('btnClear').disabled) this.clearPassage();
      } else if (e.key === 'd' || e.key === 'D') {
        if (!$('btnReadPassage').disabled) this.readPassage();
      } else if (e.key === 'u' || e.key === 'U') {
        if (this.directHd.active || this.vision.targetLock.active) {
          this.directHd.unlock();
          this.vision.unlockTarget();
          this.clearCam2Prior();
          this.lastStereoCam1Sample = null;
          this.lastStereoCam2Sample = null;
          this.lastStereoMissMm = null;
          this.cam1LockInfo = null;
          this.lensDirty = true;
          this.updateLockUI();
          this.showToast('Target unlocked');
        }
      }
    });

    // A reload throws away the 3D calibration, active uploads/saves, and any unsaved line: ask first.
    window.addEventListener('beforeunload', (e) => {
      if (
        this.stereoCalibModel ||
        (this.source === 'webcam' && this.kinematics.hasAnyWriting()) ||
        this.savingSample ||
        this.calibUploadJobs.length > 0 ||
        this.stereoCalib.active
      ) {
        e.preventDefault();
        e.returnValue = '';
      }
    });

    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space') this.kinematics.spacebarDown = false;
    });
  }

  /**
   * Accessible Drawer Open/Close:
   * - Closed drawer has `inert` + `display: none` (never steals Tab focus, never widens phone page!)
   * - Opening mounts it, removes `inert`, and moves focus cleanly inside.
   * - Closing restores `inert` and returns focus to the Settings trigger button.
   */
  setDrawer(open) {
    this.drawerOpen = open;
    const drawer = $('labDrawer');
    const backdrop = $('drawerBackdrop');
    $('btnOpenDrawer').setAttribute('aria-expanded', String(open));
    drawer.setAttribute('aria-hidden', String(!open));

    if (open) {
      this.lastFocusedBeforeDrawer = document.activeElement;
      drawer.removeAttribute('inert');
      drawer.classList.add('mounted');
      backdrop.classList.remove('hidden');
      requestAnimationFrame(() => {
        backdrop.classList.add('open');
        drawer.classList.add('open');
        $('btnCloseDrawer').focus();
      });
    } else {
      drawer.setAttribute('inert', '');
      backdrop.classList.remove('open');
      drawer.classList.remove('open');
      setTimeout(() => {
        if (!this.drawerOpen) {
          backdrop.classList.add('hidden');
          drawer.classList.remove('mounted');
        }
      }, 220);
      if (this.lastFocusedBeforeDrawer && typeof this.lastFocusedBeforeDrawer.focus === 'function') {
        this.lastFocusedBeforeDrawer.focus();
      } else {
        $('btnOpenDrawer').focus();
      }
    }
  }

  switchSource(nextSource) {
    if (this.source === nextSource && this.running) return;
    const prevSource = this.source;
    this.stopCurrentSource();
    if (prevSource === 'webcam' && nextSource !== 'webcam') {
      this.sampleTakes = [];
    }
    this.source = nextSource;

    $('btnSourceWebcam').classList.toggle('active', nextSource === 'webcam');
    $('btnSourceClip').classList.toggle('active', nextSource === 'clip');
    $('btnSourceSim').classList.toggle('active', nextSource === 'simulator');
    this.simControls.classList.toggle('hidden', nextSource !== 'simulator');
    this.clipControls.classList.toggle('hidden', nextSource !== 'clip');
    $('btnSaveClip').classList.toggle('hidden', nextSource !== 'webcam');
    $('btnToggleStereo')?.classList.toggle('hidden', nextSource !== 'webcam');
    if (nextSource !== 'webcam' && this.stereoEnabled) {
      this.toggleStereoMode(false);
    }

    if (nextSource === 'simulator') {
      $('chkMirrorX').checked = false;
      this.kinematics.setConfig({
        mirrorX: false,
        invertY: false,
        leverLengthPx: 114,
        yGain: 1.41,
        liftThresholdPx: 3.5,
        penUpMode: 'hmm',
        autoLineWrap: true,
        deskewLines: true,
      });
      $('selPenUpMode').value = 'hmm';
      $('rngLever').value = '114';
      $('valLever').textContent = '114 px';
      $('rngYGain').value = '1.41';
      $('valYGain').textContent = '1.41×';
      $('rngLiftThresh').value = '3.5';
      $('valLiftThresh').textContent = '3.5 px';
      $('btnStartCamera').textContent = 'Run Demo';
    } else if (nextSource === 'clip') {
      $('chkMirrorX').checked = true;
      const bf = Math.max(0.25, Math.min(0.98, this.savedWebcamBlindfoldRatio ?? 0.90));
      const bfPct = Math.round(bf * 100);
      this.vision.setConfig({ blindfoldRatio: bf });
      $('rngBlindfold').value = String(bfPct);
      $('valBlindfold').textContent = `${bfPct}%`;
      this.setNotebookPose(this.notebookPose, false, false);
      const lift = this.kinematics.calibration.model?.liftThresholdPx ?? 3.5;
      this.kinematics.setConfig({ mirrorX: true, leverLengthPx: 48, penUpMode: 'hmm', liftThresholdPx: lift });
      $('selPenUpMode').value = 'hmm';
      $('rngLiftThresh').value = String(lift);
      $('valLiftThresh').textContent = `${lift.toFixed(1)} px`;
      $('rngLever').value = '48';
      $('valLever').textContent = '48 px';
      $('btnStartCamera').textContent = 'Play Clip';
      this.refreshSavedClips(true);
    } else {
      $('chkMirrorX').checked = true;
      const bf = Math.max(0.25, Math.min(0.98, this.savedWebcamBlindfoldRatio ?? 0.90));
      const bfPct = Math.round(bf * 100);
      this.vision.setConfig({ blindfoldRatio: bf });
      $('rngBlindfold').value = String(bfPct);
      $('valBlindfold').textContent = `${bfPct}%`;
      this.setNotebookPose(this.notebookPose, false, false);
      const lift = this.kinematics.calibration.model?.liftThresholdPx ?? 3.5;
      this.kinematics.setConfig({ mirrorX: true, leverLengthPx: 48, penUpMode: 'hmm', liftThresholdPx: lift });
      $('selPenUpMode').value = 'hmm';
      $('rngLiftThresh').value = String(lift);
      $('valLiftThresh').textContent = `${lift.toFixed(1)} px`;
      $('rngLever').value = '48';
      $('valLever').textContent = '48 px';
      $('btnStartCamera').textContent = 'Start Webcam';
    }
  }

  toggleActiveSource() {
    if (this.source === 'simulator') {
      this.runSimulatedPassage();
    } else if (this.source === 'clip') {
      if (this.running) {
        this.toggleClipPlayback();
      } else {
        const selVal = $('selSavedClip').value;
        if (selVal) this.loadClipUrl(selVal);
        else this.showToast('Record a clip in Webcam mode or click Load Video.');
      }
    } else if (this.running) {
      this.stopCurrentSource();
    } else {
      this.startWebcam();
    }
  }

  updateLockUI() {
    const locked = this.directHd.active || this.vision.targetLock.active;
    $('btnUnlockTarget').classList.toggle('hidden', !locked);
    $('lensHint').textContent = locked
      ? 'Pen locked · Click pen again to re-lock'
      : 'Click pen top to lock · Drag line to block paper';
  }

  getActiveHdSampler() {
    if (this.source === 'webcam') return (req) => this.sampleVideoHdPatch(this.video, req);
    if (this.source === 'clip') return (req) => this.sampleVideoHdPatch(this.clipVideo, req);
    return (req) => this.simulator.sampleHdPatch(req);
  }

  stopCurrentSource() {
    const hadActiveTake = Boolean(this.take);
    if (this.stereoCalib.capturing) this.cancelStereoCalibWizard();
    if (this.source === 'webcam' && this.kinematics.recording) this.toggleRecording(); // keep the take that is running
    const stopTakePromise = hadActiveTake ? this._lastEndTakePromise : null;
    this.stopRawClipRecording(false);
    this.cameraStartToken++; // Cancels any in-flight getUserMedia() stream!
    this.running = false;
    this.loopToken++; // Immediately cancels any pending rAF / rVFC loop!
    this.lastVideoMediaTime = -1;
    this.fpsTimestamps = [];
    this.measuredFps = 0;
    this.hudTrail = [];
    this.directHd.unlock();
    this.vision.unlockTarget();
    this.clearCam2Prior();
    this.lastStereoCam1Sample = null;
    this.lastStereoCam2Sample = null;
    this.lastStereoMissMm = null;
    this.cam1LockInfo = null;
    this.updateLockUI();
    this.kinematics.stopRecording({ dt0Ms: this.stereoReconstructor?.dt0Ms ?? this.stereoCalibModel?.dt0Ms ?? 0 });
    this.updateRecordState();
    const oldStream = this.stream;
    this.stream = null;
    const oldMicStream = this.micStream;
    this.micStream = null;
    this.micToken++;
    this.micOpening = null;
    if (oldStream || oldMicStream) {
      const stopTracks = () => {
        oldStream?.getTracks().forEach((t) => t.stop());
        oldMicStream?.getTracks().forEach((t) => t.stop());
      };
      if (stopTakePromise) {
        Promise.race([stopTakePromise, new Promise((r) => setTimeout(r, 250))]).finally(stopTracks);
      } else {
        stopTracks();
      }
    }
    if (oldStream) {
      this.markStereoCalibStale('the MacBook camera was restarted since the calibration');
    }
    this.video.srcObject = null;
    this.clipVideo.pause();
    this.cameraEmptyOverlay.classList.remove('hidden');
    this.calibOverlay.classList.add('hidden');
    $('btnCalibrate').disabled = true;
    $('btnSaveClip').disabled = true;
    $('btnRecord').disabled = true;
    $('btnNewLine').disabled = true;
    $('btnStartCamera').textContent =
      this.source === 'simulator' ? 'Run Demo' : this.source === 'clip' ? 'Play Clip' : 'Start Webcam';
    $('quietTelemetry').textContent = 'Paper blocked · Ready';
    this.updateTelemetryStrip(null);
    this.setStatus('Ready', '');
  }

  async refreshSavedClips(autoLoadFirst = false) {
    try {
      const res = await fetch('/api/clips', { headers: API_HEADERS });
      const data = await res.json();
      const sel = $('selSavedClip');
      const prev = sel.value;
      if (!data.ok || !data.clips || data.clips.length === 0) {
        sel.innerHTML = '<option value="">No saved clips yet — record one in Webcam mode</option>';
        return;
      }
      sel.innerHTML = '';
      for (const c of data.clips.filter((k) => !/-sound\.\w+$/.test(k.name))) {
        const opt = document.createElement('option');
        opt.value = c.url;
        const mb = (c.sizeBytes / (1024 * 1024)).toFixed(1);
        opt.textContent = `${c.name} (${mb} MB)`;
        sel.appendChild(opt);
      }
      if (prev && data.clips.some((c) => c.url === prev)) sel.value = prev;
      if (autoLoadFirst && sel.value) this.loadClipUrl(sel.value);
    } catch {
      // Ignore offline fetch
    }
  }

  async loadClipUrl(url, displayName = '') {
    try {
      this.clipVideo.src = url;
      this.clipVideo.loop = $('chkClipLoop').checked;
      await this.clipVideo.play();

      this.syncProcessingDimensions(this.clipVideo.videoWidth, this.clipVideo.videoHeight);
      this.cameraEmptyOverlay.classList.add('hidden');
      $('btnCalibrate').disabled = false;
      $('btnRecord').disabled = false;
      $('btnNewLine').disabled = false;
      $('btnClipPlayPause').disabled = false;
      $('btnClipRestart').disabled = false;
      $('btnClipPlayPause').textContent = 'Pause';
      $('btnStartCamera').textContent = 'Pause Clip';

      this.resizeOpticalCanvas();
      this.setStatus('Clip playing', 'ready');
      this.showToast(`Loaded ${displayName || 'saved clip'} — click your pen top to lock`);
      this.ensureNeuralReady();

      this.startFrameLoop();
    } catch (err) {
      this.showToast(`Could not play clip: ${err.message}`);
    }
  }

  toggleClipPlayback() {
    if (!this.clipVideo.src) return;
    if (this.clipVideo.paused) {
      this.clipVideo.play().catch(() => {});
      $('btnClipPlayPause').textContent = 'Pause';
      $('btnStartCamera').textContent = 'Pause Clip';
    } else {
      this.clipVideo.pause();
      $('btnClipPlayPause').textContent = 'Play';
      $('btnStartCamera').textContent = 'Play Clip';
    }
  }

  _pickVideoMimeType() {
    // Prioritize hardware VideoToolbox H.264 on Apple Silicon (avoids dual software libvpx-vp9 CPU burn!).
    // Never use Level 3.0 avc1.42E01E (caps at 480p30); avc1.42E02A is Constrained Baseline L4.2 (1080p60, 0 B-frames).
    const mimeCandidates = [
      'video/webm;codecs=h264',
      'video/mp4;codecs=avc1.42E02A',
      'video/mp4;codecs=avc1',
      'video/webm;codecs=vp8',
      'video/webm;codecs=vp9',
      'video/webm',
    ];
    return mimeCandidates.find((m) => window.MediaRecorder?.isTypeSupported?.(m)) || '';
  }

  async _uploadClipBlob(blob, stemName = '') {
    if (!blob || blob.size < 100) return null;
    const qs = stemName ? `?name=${encodeURIComponent(stemName)}` : '';
    const res = await fetch(`/api/clips${qs}`, {
      method: 'POST',
      headers: {
        'Content-Type': blob.type || 'video/webm',
        ...API_HEADERS,
      },
      body: blob,
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || 'Clip upload failed');
    return data;
  }

  toggleRawClipRecording() {
    if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
      this.stopRawClipRecording(true);
      return;
    }
    if (this.kinematics.recording) return this.showToast('Stop recording first');
    if (!this.stream) return this.showToast('Start your webcam first.');

    const mimeType = this._pickVideoMimeType();
    const hasStereoCam = Boolean(this.stereoRunning && this.stereoStream);

    try {
      this.clipChunks = [];
      this.stereoClipChunks = [];
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const stopPromises = [];

      const recOpts = { ...(mimeType ? { mimeType } : {}), videoBitsPerSecond: TAKE_VIDEO_BPS };
      this.mediaRecorder = new MediaRecorder(this.stream, recOpts);
      this.mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) this.clipChunks.push(e.data);
      };
      stopPromises.push(
        new Promise((resolve) => {
          this.mediaRecorder.onstop = () => resolve();
        })
      );

      if (hasStereoCam) {
        this.stereoMediaRecorder = new MediaRecorder(this.stereoStream, recOpts);
        this.stereoMediaRecorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) this.stereoClipChunks.push(e.data);
        };
        stopPromises.push(
          new Promise((resolve) => {
            this.stereoMediaRecorder.onstop = () => resolve();
          })
        );
      } else {
        this.stereoMediaRecorder = null;
      }

      Promise.all(stopPromises).then(async () => {
        clearInterval(this.clipRecTimer);
        const btn = $('btnSaveClip');
        btn.classList.remove('btn-saving-clip');
        btn.textContent = 'Save Clip';
        const shouldDiscard = this.discardNextClip;
        this.discardNextClip = false;
        if (shouldDiscard || this.clipChunks.length === 0) {
          this.clipChunks = [];
          this.stereoClipChunks = [];
          return;
        }

        const type1 = this.mediaRecorder?.mimeType || mimeType || 'video/webm';
        const type2 = this.stereoMediaRecorder?.mimeType || mimeType || 'video/webm';
        const blob1 = new Blob(this.clipChunks, { type: type1 });
        const blob2 = this.stereoClipChunks.length > 0 ? new Blob(this.stereoClipChunks, { type: type2 }) : null;
        this.clipChunks = [];
        this.stereoClipChunks = [];
        try {
          btn.disabled = true;
          btn.textContent = 'Saving…';
          const up1 = await this._uploadClipBlob(blob1, blob2 ? `clip-${stamp}-cam1` : '');
          const up2 = blob2 ? await this._uploadClipBlob(blob2, `clip-${stamp}-cam2`) : null;
          this.showToast(up2 ? `Saved ${up1.name} + ${up2.name}` : `Saved ${up1.name}`);
        } catch (err) {
          this.showToast(`Could not save clip: ${err.message}`);
        } finally {
          btn.disabled = !this.stream;
          btn.textContent = 'Save Clip';
        }
      });

      this.mediaRecorder.start(1000);
      if (this.stereoMediaRecorder) this.stereoMediaRecorder.start(1000);
      this.clipRecStartMs = performance.now();
      const btn = $('btnSaveClip');
      btn.classList.add('btn-saving-clip');
      btn.textContent = 'Stop 0s';
      this.showToast(hasStereoCam ? 'Recording paired Cam 1 + Cam 2 clips (max 30s)' : 'Recording raw clip (max 30s)');

      this.clipRecTimer = setInterval(() => {
        const sec = Math.floor((performance.now() - this.clipRecStartMs) / 1000);
        btn.textContent = `Stop ${sec}s`;
        if (sec >= 30) this.stopRawClipRecording(true);
      }, 300);
    } catch (err) {
      this.showToast(`Clip recording unavailable: ${err.message}`);
    }
  }

  stopRawClipRecording(save = true) {
    clearInterval(this.clipRecTimer);
    this.discardNextClip = !save;
    if (!save) {
      this.clipChunks = [];
      this.stereoClipChunks = [];
    }
    if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
      this.mediaRecorder.stop();
    }
    if (this.stereoMediaRecorder && this.stereoMediaRecorder.state === 'recording') {
      this.stereoMediaRecorder.stop();
    }
  }

  /**
   * Film the running cameras and keep, per camera, every frame time and raw tracker reading on the shared page clock.
   * Everything belongs to the returned take, so a later take can never overwrite or empty an earlier one.
   */
  beginTake({ video = true } = {}) {
    const mimeType = this._pickVideoMimeType();
    const take = { startedAt: new Date().toISOString(), mimeType: mimeType || 'video/webm', cams: {}, problems: [], stopMs: null };
    const film = (cam, stream) => {
      const c = (take.cams[cam] = { rec: null, chunks: [], rows: [], startCallMs: performance.now(), startMs: null, stopped: Promise.resolve() });
      if (!video) return;
      try {
        const rec = new MediaRecorder(stream, { ...(mimeType ? { mimeType } : {}), videoBitsPerSecond: TAKE_VIDEO_BPS });
        rec.ondataavailable = (e) => { if (e.data && e.data.size > 0) c.chunks.push(e.data); };
        rec.onstart = () => { c.startMs = performance.now(); };
        rec.onerror = (e) => take.problems.push(`${cam} video: ${e.error?.message || 'recorder error'}`);
        c.stopped = new Promise((resolve) => { rec.onstop = resolve; });
        c.startCallMs = performance.now();
        rec.start(1000);
        c.rec = rec;
      } catch (err) {
        c.stopped = Promise.resolve();
        take.problems.push(`${cam} video did not start: ${err.message}`);
      }
    };
    if (this.stream) film('cam1', this.stream);
    if (this.stereoRunning && this.stereoStream) film('cam2', this.stereoStream);
    this.take = take;
    return take;
  }

  /** Called for every camera frame while filming. A frame without a tracked pen is stored as its time only. */
  noteTakeFrame(cam, tMs, track, presented = null) {
    const c = this.take?.cams[cam];
    if (!c || this.take.stopMs !== null) return;
    if (Number.isFinite(presented)) { c.firstFrame ??= presented; c.lastFrame = presented; }
    const W = track?.hdSize?.w;
    c.rows.push(
      track?.detected && W && track.isoRawTip && track.rawShaftDown
        ? [tMs, track.isoRawTip.x * W, track.isoRawTip.y * W, track.rawShaftDown.x, track.rawShaftDown.y, track.confidence].map((v, i) => Number(v.toFixed(i === 0 || i > 4 ? 2 : i > 2 ? 5 : 3)))
        : [Number(tMs.toFixed(2))]
    );
  }

  /**
   * Open the microphone for the takes. Its sound goes into a file of its own, so it can never delay, stop or shift a camera's film.
   * Returns the stream, or null with the reason in this.micNote. Never throws, and nothing waits for it.
   */
  openMic() {
    if (this.micStream?.getAudioTracks()[0]?.readyState === 'live') return Promise.resolve(this.micStream);
    if (this.micOpening) return this.micOpening;
    const myToken = this.micToken;
    const pending = (async () => {
      try {
        const get = (own) => navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, ...(own ? { deviceId: { ideal: own.deviceId } } : {}) } });
        // This Mac's own microphone rather than the iPhone's or a headset's. The names show only once a microphone was allowed.
        const ownMic = async () => (await navigator.mediaDevices.enumerateDevices()).find((d) => d.kind === 'audioinput' && /macbook|built-in/i.test(d.label));
        let own = await ownMic();
        let stream = await get(own);
        if (myToken !== this.micToken) {
          stream.getTracks().forEach((t) => t.stop());
          return null;
        }
        if (!own) {
          own = await ownMic();
          if (myToken !== this.micToken) {
            stream.getTracks().forEach((t) => t.stop());
            return null;
          }
          if (own && stream.getAudioTracks()[0]?.getSettings?.().deviceId !== own.deviceId) {
            stream.getTracks().forEach((t) => t.stop());
            stream = await get(own);
            if (myToken !== this.micToken) {
              stream.getTracks().forEach((t) => t.stop());
              return null;
            }
          }
        }
        this.micStream = stream;
        this.micNote = null;
        return this.micStream;
      } catch (err) {
        if (myToken === this.micToken) {
          this.micStream = null;
          this.micNote = err?.name === 'NotAllowedError' ? 'microphone not allowed' : err?.name === 'NotFoundError' ? 'no microphone found' : `microphone failed: ${err?.message || err}`;
        }
        return null;
      } finally {
        if (this.micOpening === pending) this.micOpening = null;
      }
    })();
    this.micOpening = pending;
    return pending;
  }

  closeMic() {
    this.micToken++;
    this.micOpening = null;
    this.micStream?.getTracks().forEach((t) => t.stop());
    this.micStream = null;
  }

  wantsSound() {
    return Boolean($('chkFtSaveVideo')?.checked && $('chkFtSaveSound')?.checked);
  }

  /** Record sound beside a running take. Whatever goes wrong here is written down with the take and shown, and the take goes on. */
  async recordTakeSound(take) {
    const s = (take.sound = { rec: null, chunks: [], startCallMs: performance.now(), startMs: null, endMs: null, note: null, stopped: Promise.resolve() });
    const show = (text) => { if (this.take === take && this.kinematics.recording) this.setStatus(`${this.stereoEnabled && this.stereoCalibModel ? 'Recording 3D' : 'Recording'} · ${text}`, 'recording'); };
    const fail = (why) => {
      s.note ??= why;
      show(`no sound: ${s.note}`);
    };
    setTimeout(() => { if (!s.rec && !s.note) show('no sound yet: is the browser asking for the microphone?'); }, 700);
    try {
      const mic = await this.openMic();
      if (take.stopMs !== null) return;
      if (!mic) return fail(this.micNote);
      const track = mic.getAudioTracks()[0];
      const mimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4'].find((m) => window.MediaRecorder?.isTypeSupported?.(m)) || '';
      const rec = new MediaRecorder(new MediaStream([track]), { ...(mimeType ? { mimeType } : {}), audioBitsPerSecond: 128000 });
      s.mimeType = (mimeType || 'audio/webm').split(';')[0];
      s.label = track.label || null;
      s.settings = track.getSettings?.() || null;
      rec.ondataavailable = (e) => { if (e.data && e.data.size > 0) s.chunks.push(e.data); };
      rec.onstart = () => { s.startMs = performance.now(); show('sound on'); };
      rec.onerror = (e) => fail(`sound recorder: ${e.error?.message || 'error'}`);
      s.stopped = new Promise((resolve) => {
        rec.onstop = () => {
          s.endMs ??= performance.now();
          if (take.stopMs === null) fail('microphone lost during the take');
          resolve();
        };
      });
      s.startCallMs = performance.now();
      rec.start(1000);
      s.rec = rec;
    } catch (err) {
      fail(`sound did not start: ${err?.message || err}`);
    }
  }

  async endTake(take) {
    if (this.take === take) this.take = null;
    take.stopMs ??= performance.now();
    try { if (take.sound?.rec && take.sound.rec.state !== 'inactive') take.sound.rec.stop(); } catch { /* the films matter, not the sound */ }
    if (take.sound && !take.sound.rec) take.sound.note ??= 'the microphone was not ready before the take ended';
    for (const c of Object.values(take.cams)) {
      try {
        if (c.rec && c.rec.state !== 'inactive') c.rec.stop();
      } catch {
        /* recorder already inactive */
      }
    }
    const waitAll = Promise.all(
      [...Object.values(take.cams), ...(take.sound ? [take.sound] : [])].map((c) =>
        Promise.race([c.stopped, new Promise((r) => setTimeout(r, c === take.sound ? 1500 : 4000))])
      )
    );
    this._lastEndTakePromise = waitAll;
    await waitAll;
    if (!this.wantsSound()) this.closeMic();
    return take;
  }

  /** Upload a finished take's clips and return what has to be saved next to them. Clips already uploaded are not sent again. */
  async uploadTake(take, stem, withClips = true) {
    const out = { startedAt: take.startedAt, stopMs: Number(take.stopMs.toFixed(2)), ...(take.missMm !== undefined ? { worstMissMm: Number(take.missMm.toFixed(2)), offTrack: Boolean(take.offTrack) } : {}), rowFormat: 't_ms,x_px,y_px,ux,uy,confidence', cams: {} };
    const uploadJobs = [];
    for (const [cam, c] of Object.entries(take.cams)) {
      if (withClips && !c.clip && c.chunks.length > 0) {
        const cMime = c.rec?.mimeType || take.mimeType || 'video/webm';
        uploadJobs.push(
          this._uploadClipBlob(new Blob(c.chunks, { type: cMime }), `${stem}-${cam}`).then((res) => {
            c.clip = res?.name || null;
            if (c.clip) c.chunks.length = 0;
          })
        );
      }
    }
    const s = take.sound;
    if (s && withClips && !s.clip && s.chunks.length > 0) {
      uploadJobs.push(
        this._uploadClipBlob(new Blob(s.chunks, { type: s.mimeType }), `${stem}-sound`)
          .then((res) => {
            s.clip = res?.name || null;
            if (s.clip) s.chunks.length = 0;
            if (s.note?.startsWith('sound not saved')) s.note = null; // a second try worked
          })
          .catch((err) => {
            s.note ??= `sound not saved: ${err.message}`;
          })
      );
    }
    if (uploadJobs.length > 0) await Promise.all(uploadJobs);
    for (const [cam, c] of Object.entries(take.cams)) {
      out.cams[cam] = { clip: c.clip || null, startCallMs: Number(c.startCallMs.toFixed(2)), startMs: c.startMs === null ? null : Number(c.startMs.toFixed(2)), framesSent: c.firstFrame === undefined ? null : c.lastFrame - c.firstFrame + 1, rows: c.rows };
    }
    if (s) {
      const ms = (v) => (v === null ? null : Number(v.toFixed(2)));
      out.sound = { clip: s.clip || null, startCallMs: ms(s.startCallMs), startMs: ms(s.startMs), endMs: ms(s.endMs), note: s.note, label: s.label || null, settings: s.settings || null };
    }
    return out;
  }

  startSampleVideoCapture() {
    if (this.source !== 'webcam' || !this.stream) return;
    const wanted = Boolean($('chkFtSaveVideo')?.checked);
    const busy = this.mediaRecorder?.state === 'recording';
    const take = this.beginTake({ video: wanted && !busy });
    if (this.wantsSound()) this.recordTakeSound(take); // not awaited: the cameras never wait for the microphone
    if (wanted && busy) take.problems.push('video: stop Save Clip first');
    if (take.problems.length > 0) this.showToast(`NOT filming this take: ${take.problems.join('; ')}`, 12000);
    else if (this.stereoEnabled && !this.stereoCalibModel) this.showToast('3D is not calibrated: this line will be saved without a 3D path', 8000);
  }

  /** Ends the running take and keeps it with the current prompt, or throws it away. */
  stopSampleVideoCapture(discard = false) {
    const take = this.take;
    if (!take) return;
    const done = this.endTake(take);
    if (!discard) this.sampleTakes.push(done);
  }

  async refreshCameraList() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === 'videoinput');
      const sel = $('selCameraDevice');
      const prev = this.selectedDeviceId;
      sel.innerHTML = '<option value="">Default Webcam (HD 720p)</option>';
      cams.forEach((cam, idx) => {
        const opt = document.createElement('option');
        opt.value = cam.deviceId;
        opt.textContent = cam.label || `Camera ${idx + 1}`;
        sel.appendChild(opt);
      });
      if (prev && cams.some((c) => c.deviceId === prev)) {
        sel.value = prev;
      } else if (this.savedCam1Label) {
        const match1 = cams.find((c) => this.normalizeCamLabel(c.label) === this.savedCam1Label);
        if (match1) {
          sel.value = match1.deviceId;
          this.selectedDeviceId = match1.deviceId;
        }
      }

      const sel2 = $('selStereoCamera');
      if (sel2) {
        const prev2 = this.stereoDeviceId;
        const primaryId = this.stream?.getVideoTracks?.()[0]?.getSettings?.()?.deviceId || this.selectedDeviceId;
        sel2.innerHTML = '<option value="">Select 2nd Camera…</option>';
        let autoPick = '';
        let savedPick2 = '';
        cams.forEach((cam, idx) => {
          const opt = document.createElement('option');
          opt.value = cam.deviceId;
          const lbl = cam.label || `Camera ${idx + 1}`;
          opt.textContent = lbl;
          sel2.appendChild(opt);
          if (
            !savedPick2 &&
            this.savedCam2Label &&
            cam.deviceId &&
            cam.deviceId !== primaryId &&
            this.normalizeCamLabel(lbl) === this.savedCam2Label
          ) {
            savedPick2 = cam.deviceId;
          }
          if (
            !autoPick &&
            cam.deviceId &&
            cam.deviceId !== primaryId &&
            /iphone|continuity/i.test(lbl) &&
            !/desk view/i.test(lbl)
          ) {
            autoPick = cam.deviceId;
          }
        });
        if (!autoPick && cams.length >= 2) {
          const other =
            cams.find((c) => c.deviceId && c.deviceId !== primaryId && !/desk view/i.test(c.label || '')) ||
            cams.find((c) => c.deviceId && c.deviceId !== primaryId);
          if (other) autoPick = other.deviceId;
        }
        if (prev2 && prev2 !== primaryId && cams.some((c) => c.deviceId === prev2)) {
          sel2.value = prev2;
        } else if (savedPick2) {
          sel2.value = savedPick2;
          this.stereoDeviceId = savedPick2;
        } else if (autoPick) {
          sel2.value = autoPick;
          this.stereoDeviceId = autoPick;
        }
      }
    } catch {
      // Ignore enumeration errors
    }
  }

  async startWebcam() {
    this.stopCurrentSource();
    const myCamToken = ++this.cameraStartToken;
    try {
      this.setStatus('Starting camera…', '');
      const videoConstraints = {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 60 },
      };
      if (this.selectedDeviceId) videoConstraints.deviceId = { exact: this.selectedDeviceId };
      else videoConstraints.facingMode = 'user';

      const newStream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
      // Guard against double-click or source-switch while getUserMedia was pending!
      if (myCamToken !== this.cameraStartToken) {
        newStream.getTracks().forEach((t) => t.stop());
        return;
      }
      this.stream = newStream;
      this.video.srcObject = this.stream;
      await this.video.play();
      if (myCamToken !== this.cameraStartToken) {
        this.stopCurrentSource();
        return;
      }
      await this.refreshCameraList();

      this.syncProcessingDimensions(this.video.videoWidth, this.video.videoHeight);
      this.resizeOpticalCanvas();
      this.cameraEmptyOverlay.classList.add('hidden');
      $('btnCalibrate').disabled = false;
      $('btnSaveClip').disabled = false;
      $('btnRecord').disabled = false;
      $('btnNewLine').disabled = false;
      $('btnStartCamera').textContent = 'Stop Camera';
      this.setStatus('Camera live', 'ready');
      this.showToast('Click directly on your pen top to lock tracking');
      this.refreshIntrinsicsUI();
      this.saveRigSettings();
      this.startFrameLoop();
    } catch (err) {
      this.setStatus('Camera blocked', '');
      this.showToast(`Could not open webcam: ${err.message}`);
    }
  }

  setNotebookPose(pose, announce = false, persist = true) {
    const isFlat = pose === 'flat';
    this.notebookPose = isFlat ? 'flat' : 'tilted';
    $('btnPoseTilted')?.classList.toggle('active', !isFlat);
    $('btnPoseFlat')?.classList.toggle('active', isFlat);
    $('chkInvertY').checked = isFlat;
    this.kinematics.setConfig({ invertY: isFlat });
    const angleInfo = this.kinematics.setCameraElevationDeg(isFlat ? 25 : 45);
    this.updateAngleUI(angleInfo);
    this.renderPassageCanvas();
    if (persist) this.saveRigSettings();
    if (announce) {
      this.showToast(
        isFlat
          ? 'Flat Desk pose: vertical strokes inverted to match downward-looking camera'
          : 'Tilted 45° pose: standard upright stroke orientation'
      );
    }
  }

  /**
   * Lock supported manual camera controls independently (each property in its own applyConstraints
   * call so an unsupported focusMode never aborts exposure/white-balance locking). Called 350 ms
   * after click-to-lock while the pen is actually at working distance instead of on empty-wall boot.
   */
  async lockTrackAutoControls(stream, isStillCurrentFn = null) {
    if (!stream || (typeof isStillCurrentFn === 'function' && !isStillCurrentFn())) return;
    const track = stream.getVideoTracks?.()[0];
    if (!track || track.readyState !== 'live' || typeof track.getCapabilities !== 'function') return;
    let caps;
    try {
      caps = track.getCapabilities();
    } catch {
      return;
    }
    if (!caps || typeof caps !== 'object') return;
    for (const prop of ['whiteBalanceMode', 'focusMode', 'exposureMode']) {
      if (typeof isStillCurrentFn === 'function' && !isStillCurrentFn()) return;
      if (!Array.isArray(caps[prop]) || !caps[prop].includes('manual')) continue;
      try {
        await track.applyConstraints({ advanced: [{ [prop]: 'manual' }] });
      } catch {
        // Safely ignore individual unsupported constraint without blocking the remaining properties
      }
    }
  }

  snapshotTrackerSpot(t) {
    return {
      ...t,
      spot: null,
      otherSpot: false,
      anchor: t.anchor ? t.anchor.slice() : null,
      end: t.end ? { ...t.end, T: t.end.T ? t.end.T.slice() : null } : null,
      sv: 1.0,
    };
  }

  /**
   * A click on the pen. The 3D belongs to the one spot of the pen that was locked when the calibration began (tracker.spot); a second click
   * lands some px beside it (8 px in one camera: about 7 more letters in 100 wrong). So look for that spot around the click first.
   * Returns what lockAt() returns, plus sameSpot: true (found), false (not found: calibrate again), null (no calibration yet).
   */
  lockPen(tracker, xNorm, yNorm, blindfoldRatio, sampler) {
    const spot = tracker.spot, hit = tracker.lockAt(xNorm, yNorm, blindfoldRatio, sampler);
    if (!hit) return hit;
    if (
      this.source !== 'webcam' ||
      !(this.stereoCalibModel || this.stereoCalib.active) ||
      (this.stereoCalib.active && this.stereoCalib.step === 0 && !this.stereoCalib.capturing)
    ) {
      tracker.otherSpot = false;
      return { ...hit, sameSpot: null };
    }
    if (!spot?.anchor) {
      tracker.otherSpot = true;
      return { ...hit, sameSpot: false };
    }
    const fresh = { ...tracker };
    Object.assign(tracker, spot, {
      spot,
      x: fresh.x,
      y: fresh.y,
      th: fresh.th,
      vx: 0,
      vy: 0,
      vth: 0,
      tpl: spot.anchor.slice(),
      bank: [spot.anchor],
      end: spot.end ? { ...spot.end, T: spot.end.T ? spot.end.T.slice() : null } : null,
      endCosts: [],
      blind: 0,
      okRun: 0,
      trusted: false,
      farHit: 0,
      endMed: null,
      lastEnd: null,
      lost: false,
      lostFrames: 0,
    });
    const same = Boolean(tracker.trackFrame(performance.now(), blindfoldRatio, sampler, 384, 216)?.detected && tracker.lastScore > 0.6);
    if (!same) Object.assign(tracker, fresh);
    tracker.filters.forEach((f) => f.reset());
    tracker.vx = tracker.vy = tracker.vth = 0;
    tracker.otherSpot = !same;
    return { ...hit, sameSpot: same };
  }

  lockMessage(name, hit) {
    if (hit.sameSpot === false) return `${name}, but at another spot of the pen than in the calibration: click again, or calibrate again.`;
    if (hit.sameSpot) return `${name} at the same spot as in the calibration.`;
    return `${name}: in the zoomed picture the cross must sit on the pen top and the two lines on the pen edges. If not, click again.`;
  }

  /**
   * The picture around a click, never below the red line. Saved with every line, so that ml/retrack.mjs can lock on exactly the same
   * spot of the pen when the films are tracked again. Null when the browser cannot read it.
   */
  lockPicture(videoEl, normX, normY, blindfoldRatio) {
    try {
      const W = videoEl.videoWidth, H = videoEl.videoHeight, k = Math.max(0.5, Math.min(2.5, W / 1280));
      const x0 = Math.max(0, Math.floor(normX * W - 140 * k)), y0 = Math.max(0, Math.floor(normY * H - 50 * k));
      const w = Math.min(W, Math.ceil(normX * W + 140 * k)) - x0, h = Math.min(Math.floor(blindfoldRatio * H), Math.ceil(normY * H + 140 * k)) - y0;
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      c.getContext('2d').drawImage(videoEl, x0, y0, w, h, 0, 0, w, h);
      const png = c.toDataURL('image/png');
      c.width = 0; c.height = 0;
      return { x0, y0, w, h, png };
    } catch {
      return null;
    }
  }

  /**
   * Zoomed live picture of what a tracker holds, with a cross at the tracked point and the two barrel edges it found.
   * A click a few px beside the pen top locks on a sleeve or a highlight and still reports 98%: only looking shows it.
   */
  drawLockZoom(ctx, cw, horizonPx, videoEl, tracker, blindfoldRatio, tipX, tipY) {
    const W = videoEl?.videoWidth, H = videoEl?.videoHeight, S = Math.min(132, cw * 0.36);
    if (!W || !tracker?.active || !tracker.halfW) return;
    const R = 42 * (W / 1280), z = S / (2 * R), left = tipX > cw - S - 60 && tipY < S + 50;
    const x0 = left ? 10 : cw - S - 10, y0 = left ? 32 : 10;
    if (y0 + S > horizonPx) return;
    const sy = tracker.y - R, h = Math.min(2 * R, blindfoldRatio * H - sy);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0, S, S);
    ctx.clip();
    ctx.fillStyle = '#0c1016';
    ctx.fillRect(x0, y0, S, S);
    if (h > 1) ctx.drawImage(videoEl, tracker.x - R, sy, 2 * R, h, x0, y0, S, h * z);
    ctx.translate(x0 + S / 2, y0 + S / 2);
    ctx.strokeStyle = tracker.lost ? '#ff5a3c' : '#5fe0f0';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(-7, 0); ctx.lineTo(7, 0); ctx.moveTo(0, -7); ctx.lineTo(0, 7);
    ctx.rotate(-tracker.th);
    const e = tracker.halfW * (tracker.sv || 1) * z;
    for (const v of [-e, e]) { ctx.moveTo(v, 0); ctx.lineTo(v, S); }
    ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = tracker.lost ? '#ff5a3c' : 'rgba(120, 210, 230, 0.7)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x0, y0, S, S);
  }

  sampleVideoHdPatch(videoEl, { normX, normY, normW, normH, blindfoldRatio, maxW, maxH }) {
    const hdW = videoEl.videoWidth;
    const hdH = videoEl.videoHeight;
    if (!hdW || !hdH || videoEl.readyState < 2) return null;

    const blindfoldHdY = Math.floor(blindfoldRatio * hdH);
    const srcX = Math.max(0, Math.floor(normX * hdW));
    const srcY = Math.max(0, Math.floor(normY * hdH));
    const srcX1 = Math.min(hdW, Math.ceil((normX + normW) * hdW));
    const srcY1 = Math.min(blindfoldHdY, Math.ceil((normY + normH) * hdH));
    const srcW = srcX1 - srcX;
    const srcH = srcY1 - srcY;
    if (srcW < 16 || srcH < 20) return null;

    const scale = Math.min(1, maxW / srcW, maxH / srcH);
    const pw = Math.max(16, Math.round(srcW * scale));
    const ph = Math.max(20, Math.round(srcH * scale));

    // Only grow hdPatchCanvas — never shrink! Eliminates 120×/sec backing-store reallocations.
    if (pw > this.hdPatchCanvas.width) this.hdPatchCanvas.width = pw;
    if (ph > this.hdPatchCanvas.height) this.hdPatchCanvas.height = ph;

    this.hdPatchCtx.drawImage(videoEl, srcX, srcY, srcW, srcH, 0, 0, pw, ph);
    return {
      imageData: this.hdPatchCtx.getImageData(0, 0, pw, ph),
      srcX,
      srcY,
      srcW,
      srcH,
      hdW,
      hdH,
    };
  }

  runSimulatedPassage() {
    this.clearPassage();
    this.syncProcessingDimensions(320, 240, true);
    this.simulator.active = true;
    this.simulator.phase = 'bg-blank';
    this.simPendingWrite = true;
    this.simAutoDecoded = false;

    this.cameraEmptyOverlay.classList.add('hidden');
    $('btnCalibrate').disabled = false;
    $('btnRecord').disabled = false;
    $('btnNewLine').disabled = false;
    $('btnStartCamera').textContent = 'Restart Demo';

    $('selVisionMode').value = 'bg-sub';
    this.vision.setConfig({ mode: 'bg-sub', sensitivity: 18, blindfoldRatio: 0.58 });
    $('rngSensitivity').value = '18';
    $('valSensitivity').textContent = '18';
    $('rngBlindfold').value = '58';
    $('valBlindfold').textContent = '58%';

    this.resizeOpticalCanvas();
    this.ensureNeuralReady();
    this.startCalibration(14);
    this.startFrameLoop();
  }

  startCalibration(frames = 26) {
    this.directHd.unlock();
    this.vision.unlockTarget();
    this.clearCam2Prior();
    this.lastStereoCam1Sample = null;
    this.lastStereoMissMm = null;
    this.cam1LockInfo = null;
    this.updateLockUI();
    this.kinematics.stopRecording();
    this.updateRecordState();
    this.vision.startBackgroundCalibration(frames);
    this.calibOverlay.classList.remove('hidden');
    this.calibFill.style.width = '0%';
    this.setStatus('Calibrating…', 'ready');
  }

  /**
   * Polish ONLY the current stereo recording segment (from `stereoSegStartIdx` onward) with
   * zero-phase offline RTS smoothing, preserving earlier takes on the same line and keeping
   * raw Cam 1/2 buffers attached per line so `New Line` never duplicates Line 1 into Line 2!
   */
  finalizeCurrentStereoSegment(targetTake = this.take) {
    const line = this.kinematics.currentLine;
    if (
      this.stereoEnabled &&
      this.stereoCalibModel &&
      this.stereoSegCam1.length >= 6 &&
      this.stereoSegCam2.length >= 6
    ) {
      const offlineSeries = this.stereoReconstructor.reconstructSeries(this.stereoSegCam1, this.stereoSegCam2);
      if (offlineSeries.length >= 4) {
        this.kinematics.replaceLineRangeWithStereoSeries(line, this.stereoSegStartIdx, offlineSeries);
        // Recompute 1-second sliding-window median missMm cleanly (matching ml/retrack.mjs)
        // so takes whose bump was auto-recovered during recording aren't falsely flagged offTrack!
        if (targetTake) {
          const win = [];
          let worst = 0;
          let sawWindow = false;
          const all = [];
          for (const s of offlineSeries) {
            if (!s?.valid || s.fallback || !Number.isFinite(s.missMm)) continue;
            all.push(s.missMm);
            win.push([s.t, s.missMm]);
            while (win.length && s.t - win[0][0] > 1000) win.shift();
            if (win.length >= 20) {
              const m = win.map((q) => q[1]).sort((a, b) => a - b)[win.length >> 1];
              if (m > worst) worst = m;
              sawWindow = true;
            }
          }
          const segWorst = sawWindow
            ? worst
            : all.length
              ? all.sort((a, b) => a - b)[all.length >> 1]
              : undefined;
          if (segWorst !== undefined) {
            targetTake._offlineMissMm = Math.max(targetTake._offlineMissMm ?? 0, segWorst);
            if (targetTake.bumpRecovered) {
              targetTake.missMm = targetTake._offlineMissMm;
              targetTake.offTrack = targetTake.missMm > 2.5;
            }
          }
        }
      }
      if (!Array.isArray(line._stereoSegments)) line._stereoSegments = [];
      line._stereoSegments.push({
        cam1: this.stereoSegCam1,
        cam2: this.stereoSegCam2,
        dt0Ms: this.stereoReconstructor?.dt0Ms ?? this.stereoCalibModel?.dt0Ms ?? 0,
      });
    }
    this.stereoSegCam1 = [];
    this.stereoSegCam2 = [];
    this.stereoSegStartIdx = this.kinematics.currentLine.samples.length;
  }

  handleNewLine(announce = false) {
    if (this.kinematics.recording) {
      this.finalizeCurrentStereoSegment();
    }
    this.kinematics.startNewLine();
    this.stereoSegStartIdx = this.kinematics.currentLine.samples.length;
    this.stereoSegCam1 = [];
    this.stereoSegCam2 = [];
    this.updateLineCounter();
    this.renderPassageCanvas();
    if (announce) {
      this.showToast(`Started Line ${String(this.kinematics.lines.length).padStart(2, '0')}`);
    }
  }

  advanceFtPrompt() {
    this.showFtPrompt(this.ftPromptIdx + 1);
  }

  /** Switch between the sentences and the letter sheet. Each keeps its own place. */
  chooseFtSet(set) {
    this.ftSet = set === 'letters' ? 'letters' : 'sentences';
    if ($('selFtSet')) $('selFtSet').value = this.ftSet;
    if ($('selHudFtSet')) $('selHudFtSet').value = this.ftSet;
    $('ftLettersHelp')?.classList.toggle('hidden', this.ftSet !== 'letters');
    $('btnFtRow1')?.classList.toggle('hidden', this.ftSet !== 'letters');
    this.showFtPrompt(this.readStorage(this.ftSet === 'letters' ? FT_LETTER_STORAGE_KEY : FT_PROMPT_STORAGE_KEY));
  }

  showFtPrompt(idx, persist = true) {
    if (this.ftSet === 'letters') {
      const len = LETTER_SHEET_ROWS.length;
      const n = Math.floor(Number(idx));
      this.ftPromptIdx = Number.isFinite(n) ? ((n % len) + len) % len : 0;
      this.writeStorage(FT_LETTER_STORAGE_KEY, String(this.ftPromptIdx));
      const rowText = LETTER_SHEET_ROWS[this.ftPromptIdx];
      const idxLabel = `Letter row ${this.ftPromptIdx + 1} / ${len}${LETTER_SHEET_TEST.has(this.ftPromptIdx) ? ' · Test' : ' · Train'}`;
      if ($('inpFtPrompt')) $('inpFtPrompt').value = rowText;
      if ($('inpHudFtPrompt')) $('inpHudFtPrompt').value = rowText;
      if ($('ftPromptIndex')) $('ftPromptIndex').textContent = idxLabel;
      if ($('hudFtIndex')) $('hudFtIndex').textContent = idxLabel;
      $('btnFtRow1')?.classList.remove('hidden');
      if (persist) this.saveRigSettings();
      return;
    }
    const len = PERSONAL_FT_PROMPTS.length;
    const n = Math.floor(Number(idx));
    this.ftPromptIdx = Number.isFinite(n) ? ((n % len) + len) % len : 0;
    this.writeStorage(FT_PROMPT_STORAGE_KEY, String(this.ftPromptIdx));
    const promptText = PERSONAL_FT_PROMPTS[this.ftPromptIdx];
    const tag = isSealedFtPrompt(promptText) ? ' · Sealed Eval' : ' · Train';
    const idxLabel = `Prompt ${this.ftPromptIdx + 1} / ${len}${tag}`;
    if ($('inpFtPrompt')) $('inpFtPrompt').value = promptText;
    if ($('inpHudFtPrompt')) $('inpHudFtPrompt').value = promptText;
    if ($('ftPromptIndex')) $('ftPromptIndex').textContent = idxLabel;
    if ($('hudFtIndex')) $('hudFtIndex').textContent = idxLabel;
    $('btnFtRow1')?.classList.add('hidden');
    if (persist) this.saveRigSettings();
  }

  toggleRecording() {
    if (this.kinematics.recording) {
      const endingTake = this.take;
      this.finalizeCurrentStereoSegment(endingTake);
      if (endingTake?.offTrack) this.showToast(`This line is doubtful: the two cameras disagreed by ${endingTake.missMm.toFixed(1)} mm (good is under 1). Press Clear (C), click the pen top in both pictures, calibrate again and write the line again.`, 15000);
      this.stopSampleVideoCapture(false);
      this.kinematics.stopRecording({ dt0Ms: this.stereoReconstructor?.dt0Ms ?? this.stereoCalibModel?.dt0Ms ?? 0 });
      this.recStartPerfMs = null;
      this.cam2Worker?.postMessage({ type: 'config', recording: false });
      this.setStatus('Paused', 'ready');
      this.renderPassageCanvas();
      this.updateFilmingHudTelemetry(null);
    } else {
      if (this.stereoCalib.capturing) return this.showToast('Finish or cancel the calibration step first.');
      // 3D is off while the calibration box is open: a line written now would be saved from one camera only
      if (this.source === 'webcam' && this.stereoEnabled && this.stereoCalib.active) {
        return this.showToast('The calibration is still open: finish its 4 steps, or press Cancel there, then record.', 8000);
      }
      // Invalidate any in-flight Neon decode & clear stale results!
      this.decodeToken++;
      const readBtn = $('btnReadPassage');
      if (readBtn) {
        readBtn.innerHTML = 'Read Passage <kbd>D</kbd>';
        readBtn.disabled = !this.kinematics.hasAnyWriting();
      }
      this.lastAiResult = null;
      this.lastLocalResult = null;
      this.missWatch = null;
      $('stereoSlipBanner')?.classList.add('hidden');
      // Never mix mono and stereo samples onto the same line
      const willRecordStereo = this.source === 'webcam' && this.stereoEnabled && Boolean(this.stereoCalibModel);
      const curLine = this.kinematics.currentLine;
      if (curLine?.samples?.length > 0) {
        if ((willRecordStereo && curLine.mode !== 'stereo') || (!willRecordStereo && curLine.mode === 'stereo')) {
          this.handleNewLine(false);
        }
      }
      this.stereoSegStartIdx = this.kinematics.currentLine.samples.length;
      this.stereoSegCam1 = [];
      this.stereoSegCam2 = [];
      this.kinematics.startRecording();
      this.recStartPerfMs = performance.now();
      this.cam2Worker?.postMessage({ type: 'config', recording: true });
      this.startSampleVideoCapture();
      this.updateFilmingHudTelemetry(null);
      if (willRecordStereo && !(this.take?.problems?.length > 0)) {
        if (this.stereoCalibStale) {
          this.showToast(`Warning: ${this.stereoCalibStale} — recalibrate 3D before recording.`, 8000);
        } else if (this.directHd.otherSpot || this.stereoTracker.otherSpot) {
          this.showToast('Warning: pen was locked at another spot than calibration — click again or recalibrate.', 8000);
        }
      }
      this.setStatus(willRecordStereo ? 'Recording 3D' : 'Recording', 'recording');
    }
    this.updateRecordState();
  }

  updateRecordState() {
    const rec = this.kinematics.recording;
    $('btnRecord').classList.toggle('recording', rec);
    $('recordBtnLabel').textContent = rec ? 'Stop' : 'Record';
  }

  updateLineCounter() {
    const count = this.kinematics.lines.length;
    $('lineCounter').textContent = count === 1 ? 'Line 01' : `${count} lines`;
  }

  clearPassage() {
    this.decodeToken++; // Discard any in-flight Neon reply!
    const readBtn = $('btnReadPassage');
    if (readBtn) readBtn.innerHTML = 'Read Passage <kbd>D</kbd>';
    if (!this.stereoCalib.capturing) {
      this.stopSampleVideoCapture(true);
    }
    this.sampleTakes = [];
    if (this.kinematics.recording && !this.stereoCalib.capturing) {
      this.recStartPerfMs = performance.now();
      this.startSampleVideoCapture(); // Clear during a recording starts the line, and its film, afresh
    } else {
      this.recStartPerfMs = null;
    }
    this.missWatch = null;
    $('stereoSlipBanner')?.classList.add('hidden');
    this.lastStereoCalibModel = this.stereoCalibModel;
    this.stereoSegStartIdx = 0;
    this.stereoSegCam1 = [];
    this.stereoSegCam2 = [];
    this.kinematics.clear();
    this.lastLocalResult = null;
    this.lastAiResult = null;
    this.activeTranscriptLines = null;
    this.closeWordPicker();
    this.updateLineCounter();
    this.updateActionButtons(true);
    const badgeEl = $('transcriptSourceBadge');
    badgeEl.classList.add('hidden');
    badgeEl.classList.remove('warn');
    $('btnCopyText')?.classList.add('hidden');
    $('btnSendCorrectedToFt')?.classList.add('hidden');
    $('transcriptMeta').textContent = 'Waiting for writing';
    $('transcriptSkeleton').classList.add('hidden');
    $('transcriptOutput').classList.remove('hidden');
    $('transcriptOutput').textContent = 'Record your pen movement and click Read Passage to transcribe what you wrote.';
    $('transcriptOutput').classList.add('transcript-placeholder');
    $('transcriptSecondary').classList.add('hidden');
    $('transcriptSecondary').textContent = '';
    this.renderPassageCanvas();
    this.updateFilmingHudTelemetry(null);
  }

  setStatus(text, tone) {
    this.statusLabel.textContent = text;
    this.statusDot.className = tone ? `status-dot ${tone}` : 'status-dot';
  }

  startFrameLoop() {
    this.running = true;
    this.lastVideoMediaTime = -1;
    const token = ++this.loopToken;
    this.scheduleNextFrame(token);
  }

  scheduleNextFrame(token) {
    if (!this.running || token !== this.loopToken) return;
    const videoEl =
      this.source === 'webcam' ? this.video : this.source === 'clip' ? this.clipVideo : null;

    // Prefer requestVideoFrameCallback with TRUE capture timestamps (`captureTime` for webcam,
    // `mediaTime * 1000` for clips) so display refresh jitter never corrupts frame dt!
    if (videoEl && typeof videoEl.requestVideoFrameCallback === 'function' && !videoEl.paused) {
      videoEl.requestVideoFrameCallback((now, metadata) => {
        if (!this.running || token !== this.loopToken) return;
        const sharedClockMs =
          typeof metadata?.captureTime === 'number' && metadata.captureTime > 0
            ? metadata.captureTime
            : typeof metadata?.presentationTime === 'number' && metadata.presentationTime > 0
              ? metadata.presentationTime
              : now;
        let captureMs = sharedClockMs;
        if (this.source === 'clip' && typeof metadata?.mediaTime === 'number') {
          captureMs = metadata.mediaTime * 1000;
        }
        this.processLoopTick(captureMs, token, metadata?.mediaTime ?? null, sharedClockMs, metadata?.presentedFrames);
      });
    } else {
      requestAnimationFrame((ts) => {
        if (!this.running || token !== this.loopToken) return;
        this.processLoopTick(ts, token, null, ts);
      });
    }
  }

  processLoopTick(timestampMs, token, mediaTimeSec, sharedClockMs = timestampMs, presented = null) {
    try {
      let imageData = null;
      let hasNewVideoFrame = false;
      let simState = null;

      if (this.source === 'webcam') {
        if (this.video.readyState >= 2) {
          this.syncProcessingDimensions(this.video.videoWidth, this.video.videoHeight);
          const vTime = mediaTimeSec ?? this.video.currentTime;
          const isNewFrame = vTime !== this.lastVideoMediaTime;
          if (isNewFrame || this.lastVideoMediaTime < 0) {
            this.lastVideoMediaTime = vTime;
            hasNewVideoFrame = true;
            // Skip dead full-frame procCtx readback when Direct HD tracker is active (~14 MB/s saved!)
            if (!this.directHd.active) {
              this.procCtx.drawImage(this.video, 0, 0, this.procW, this.procH);
              imageData = this.procCtx.getImageData(0, 0, this.procW, this.procH);
            }
          }
        }
      } else if (this.source === 'clip') {
        if (this.clipVideo.readyState >= 2) {
          this.syncProcessingDimensions(this.clipVideo.videoWidth, this.clipVideo.videoHeight);
          const vTime = mediaTimeSec ?? this.clipVideo.currentTime;
          // Detect clip loop or backward seek -> insert a clean gap so we NEVER draw a fake line across the sheet!
          if (this.lastVideoMediaTime >= 0 && vTime < this.lastVideoMediaTime - 0.05) {
            this.kinematics.insertBreak(timestampMs);
          }
          const feedTracker = vTime !== this.lastVideoMediaTime;
          if (feedTracker) {
            $('clipTimeMeta').textContent = `${this.clipVideo.currentTime.toFixed(1)}s`;
            this.lastVideoMediaTime = vTime;
            hasNewVideoFrame = true;
            if (!this.directHd.active) {
              this.procCtx.drawImage(this.clipVideo, 0, 0, this.procW, this.procH);
              imageData = this.procCtx.getImageData(0, 0, this.procW, this.procH);
            }
          } else if (this.clipVideo.paused && this.lensDirty && this.lastTrackSnapshot) {
            // While paused, only redraw optical lens when UI/horizon changed (saves 60fps idle CPU!)
            this.lensDirty = false;
            this.drawOpticalLens(null, this.lastTrackSnapshot.track, this.lastTrackSnapshot.kin);
          }
        }
      } else {
        const hidePen = this.vision.calibrating || this.simulator.phase === 'bg-blank';
        const frame = this.simulator.renderFrame({
          hidePen,
          blindfoldRatio: this.vision.config.blindfoldRatio,
        });
        imageData = frame.imageData;
        simState = frame.simState;
        hasNewVideoFrame = Boolean(imageData);
      }

      if (hasNewVideoFrame) {
        const hdSampler = this.getActiveHdSampler();
        let cam1Opts = undefined;
        if (this.source === 'webcam' && this.stereoEnabled && this.stereoCalibModel && !this.stereoCalib.active && this.directHd.active) {
          const peer2 = this.lastStereoCam2Sample;
          const epipolarPrior =
            peer2?.valid && Math.abs(sharedClockMs - peer2.t) < 150
              ? this.stereoReconstructor.getEpipolarPrior(1, peer2, this.vision.config.blindfoldRatio, { needProbes: this.directHd.lostFrames > 0 })
              : null;
          cam1Opts = { epipolarPrior, stereoMissMm: this.lastStereoMissMm };
        }
        const track = this.directHd.active
          ? this.directHd.trackFrame(timestampMs, this.vision.config.blindfoldRatio, hdSampler, this.procW, this.procH, cam1Opts)
          : this.vision.processFrame(imageData, timestampMs, hdSampler);

        if (track.calibrating) {
          const pct = Math.round(track.calibrationProgress * 100);
          this.calibFill.style.width = `${pct}%`;
          this.calibText.textContent = `Calibrating background (${pct}%) — keep pen out of view`;
        } else if (!this.calibOverlay.classList.contains('hidden')) {
          this.calibOverlay.classList.add('hidden');
          if (this.source === 'simulator' && this.simPendingWrite) {
            this.simPendingWrite = false;
            const wrapped = this.simulator.loadPassage($('simPassageInput').value);
            $('secretTruthInput').value = wrapped.replace(/\n/g, ' ');
            this.kinematics.startRecording();
            this.updateRecordState();
            this.setStatus('Recording demo', 'recording');
          } else {
            this.setStatus('Ready to record', 'ready');
            this.showToast('Background calibrated');
          }
        }

        if (this.take && this.source === 'webcam') this.noteTakeFrame('cam1', sharedClockMs, track, presented);

        // Feed Cam 1 pose into Dual-Camera Stereo 3D ring buffer / calibration / recording when Stereo is active!
        if (this.source === 'webcam' && this.stereoEnabled) {
          this.handleStereoCam1Track(track, sharedClockMs);
        }

        const useStereoFusion = this.source === 'webcam' && this.stereoEnabled && Boolean(this.stereoCalibModel) && !this.stereoCalib.active;
        const kin = useStereoFusion
          ? { valid: track.detected, penDown: this.kinematics.isPenDown, liftPx: 0, projCam: null, lineNumber: this.kinematics.lines.length, lineWrapped: false }
          : this.kinematics.ingestTracking(track, this.procW, this.procH, timestampMs);
        this.lastTrackSnapshot = { track, kin };

        if (kin.lineWrapped) {
          this.updateLineCounter();
          this.notebookScroll.scrollTop = this.notebookScroll.scrollHeight;
        }

        if (this.source === 'simulator' && simState?.done && !this.simAutoDecoded) {
          this.simAutoDecoded = true;
          this.kinematics.stopRecording();
          this.updateRecordState();
          this.setStatus('Demo complete', 'ready');
          this.updateActionButtons();
          this.renderPassageCanvas();
          this.readPassage();
        }

        const nowUi = performance.now();
        const throttleHud = this.stereoEnabled && this.kinematics.recording;
        if (!throttleHud || nowUi - this.lastOpticalDrawMs >= 66) {
          this.lastOpticalDrawMs = nowUi;
          this.drawOpticalLens(imageData, track, kin);
        }
        // Rolling 1-second achieved FPS tracker (helps confirm 30 vs 60 fps camera delivery!)
        this.fpsTimestamps.push(nowUi);
        const cutoff = nowUi - 1000;
        while (this.fpsTimestamps.length > 0 && this.fpsTimestamps[0] < cutoff) {
          this.fpsTimestamps.shift();
        }
        this.measuredFps = this.fpsTimestamps.length;

        if (nowUi - this.lastTelemetryMs >= 120) {
          this.lastTelemetryMs = nowUi;
          const fpsStr = this.measuredFps >= 5 ? ` · ${this.measuredFps} fps` : '';
          if (track.detected) {
            const msStr = track.computeMs ? ` · ${track.computeMs.toFixed(1)} ms` : '';
            const lockText = track.targetLocked
              ? `Locked ${track.confidence}%`
              : `Tracking ${track.confidence}%`;
            $('quietTelemetry').textContent = `Paper blocked · ${lockText}${msStr}${fpsStr}`;
          } else if (!track.calibrating) {
            $('quietTelemetry').textContent = track.targetLocked
              ? `Paper blocked · Return pen to circle${fpsStr}`
              : `Paper blocked · Click pen top to lock${fpsStr}`;
          }
          this.updateTelemetryStrip(track);
        }

        // Throttle live passage canvas redraws (~15fps) while recording to keep frame times tiny on long passages!
        if (this.kinematics.recording) {
          this.updateActionButtons();
          if (nowUi - this.lastPassageRenderMs >= 66) {
            this.lastPassageRenderMs = nowUi;
            this.renderPassageCanvas();
          }
        }
      }
    } catch (err) {
      // Never let a single-frame error silently kill the tracking loop!
      console.error('PenTop frame error:', err);
    } finally {
      this.scheduleNextFrame(token);
    }
  }

  updateTelemetryStrip(track) {
    const elAngle = $('telAngle');
    const elConf = $('telConf');
    const elMs = $('telMs');
    const elFps = $('telFps');
    if (!elAngle) return;

    if (!track) {
      elAngle.textContent = '—';
      elAngle.className = 'tel-val';
      elConf.textContent = 'STANDBY';
      elConf.className = 'tel-val';
      elMs.textContent = '—';
      elFps.textContent = '—';
      return;
    }

    elFps.textContent = this.measuredFps >= 5 ? `${this.measuredFps} fps` : '—';
    elMs.textContent = track.computeMs ? `${track.computeMs.toFixed(1)} ms` : '—';

    if (track.detected) {
      const deg = Number.isFinite(track.angleDeg) ? track.angleDeg : null;
      elAngle.textContent = deg !== null ? `${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°` : '—';
      elAngle.className = deg !== null ? 'tel-val active' : 'tel-val';
      elConf.textContent = `${track.confidence}%`;
      elConf.className = track.confidence >= 80 ? 'tel-val ok' : 'tel-val active';
    } else {
      elAngle.textContent = '—';
      elAngle.className = 'tel-val';
      elConf.textContent = track.targetLocked ? 'LOST' : 'SEARCH';
      elConf.className = track.targetLocked ? 'tel-val warn' : 'tel-val';
    }
    if (!this.stereoEnabled || !this.stereoCalibModel) {
      this.updateFilmingHudTelemetry(null);
    }
  }

  getExclusionHatchPattern(ctx) {
    if (this.hatchPattern) return this.hatchPattern;
    const pCanvas = document.createElement('canvas');
    pCanvas.width = 12;
    pCanvas.height = 12;
    const pCtx = pCanvas.getContext('2d');
    pCtx.strokeStyle = 'rgba(148, 163, 184, 0.09)';
    pCtx.lineWidth = 1;
    pCtx.beginPath();
    pCtx.moveTo(-2, 14);
    pCtx.lineTo(14, -2);
    pCtx.moveTo(-2, 2);
    pCtx.lineTo(2, -2);
    pCtx.moveTo(10, 14);
    pCtx.lineTo(14, 10);
    pCtx.stroke();
    this.hatchPattern = ctx.createPattern(pCanvas, 'repeat');
    return this.hatchPattern;
  }

  /**
   * Retina-sharp tactical optical HUD using live CSS theme colors and precision telemetry overlays.
   */
  drawOpticalLens(imageData, track, kin) {
    if (!this.opticalLogicalW || !this.opticalLogicalH) this.resizeOpticalCanvas();
    const ctx = this.opticalCtx;
    const cw = this.opticalLogicalW || 480;
    const ch = this.opticalLogicalH || 360;
    const dpr = this.opticalDpr || 1;
    const theme = this.getCanvasTheme();

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const sx = cw / this.procW;
    const sy = ch / this.procH;
    const { x0, y0, x1, y1, blindfoldY } = track.roi;
    const horizonPx = Math.round(blindfoldY * sy);

    // Draw live video strictly above the blindfold line
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, cw, horizonPx);
    ctx.clip();

    const activeVideo =
      this.source === 'webcam' && this.video.readyState >= 2
        ? this.video
        : this.source === 'clip' && this.clipVideo.readyState >= 2
          ? this.clipVideo
          : null;

    if (activeVideo) {
      // Draw full native-HD crisp video directly onto Retina canvas (zero procCtx putImageData!)
      ctx.drawImage(activeVideo, 0, 0, cw, ch);
    } else if (imageData) {
      this.procCtx.putImageData(imageData, 0, 0);
      ctx.drawImage(this.procCanvas, 0, 0, cw, ch);
    } else {
      ctx.drawImage(this.procCanvas, 0, 0, cw, ch);
    }

    // Subtle detection mask overlay (unlocked mode)
    if (this.showMask && track.mask && !track.calibrating) {
      const mData = this.maskImgData.data;
      mData.fill(0);
      const winLabel = track.winningLabel || -1;
      for (let y = y0; y < y1; y++) {
        const row = y * this.procW;
        for (let x = x0; x < x1; x++) {
          const idx = row + x;
          if (track.mask[idx] === 1 && this.vision.labels[idx] === winLabel) {
            const p = idx * 4;
            mData[p] = 28;
            mData[p + 1] = 175;
            mData[p + 2] = 196;
            mData[p + 3] = 120;
          }
        }
      }
      this.maskCtx.putImageData(this.maskImgData, 0, 0);
      ctx.drawImage(this.maskCanvas, 0, 0, cw, ch);
    }
    ctx.restore();

    // Matte optical exclusion curtain below horizon + subtle architectural sensor hatch
    ctx.fillStyle = theme.blindfold;
    ctx.fillRect(0, horizonPx, cw, ch - horizonPx);
    const hatch = this.getExclusionHatchPattern(ctx);
    if (hatch) {
      ctx.fillStyle = hatch;
      ctx.fillRect(0, horizonPx, cw, ch - horizonPx);
    }

    // Precision corner registration L-brackets on the optical viewport
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1.25;
    const m = 10;
    const arm = 12;
    ctx.beginPath();
    ctx.moveTo(m, m + arm); ctx.lineTo(m, m); ctx.lineTo(m + arm, m);
    ctx.moveTo(cw - m - arm, m); ctx.lineTo(cw - m, m); ctx.lineTo(cw - m, m + arm);
    ctx.moveTo(m, ch - m - arm); ctx.lineTo(m, ch - m); ctx.lineTo(m + arm, ch - m);
    ctx.moveTo(cw - m - arm, ch - m); ctx.lineTo(cw - m, ch - m); ctx.lineTo(cw - m, ch - m - arm);
    ctx.stroke();

    // Crisp monospace caption inside exclusion curtain (readable on desktop & mobile!)
    const blindH = ch - horizonPx;
    if (blindH >= 24) {
      ctx.fillStyle = theme.blindfoldText;
      ctx.font = '500 11.5px "JetBrains Mono", "SF Mono", ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('OPTICAL EXCLUSION ZONE  ·  0 PAPER PX INSPECTED', cw / 2, horizonPx + blindH * 0.54);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
    }

    // Crisp crimson exclusion horizon + machined drag handle with ruler ticks
    ctx.strokeStyle = theme.horizon;
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    ctx.moveTo(0, horizonPx);
    ctx.lineTo(cw, horizonPx);
    ctx.stroke();

    ctx.fillStyle = theme.horizon;
    ctx.fillRect(cw / 2 - 26, horizonPx - 2.5, 52, 5);
    ctx.fillStyle = theme.blindfold;
    ctx.fillRect(cw / 2 - 12, horizonPx - 1, 2, 2);
    ctx.fillRect(cw / 2 - 1, horizonPx - 1, 2, 2);
    ctx.fillRect(cw / 2 + 10, horizonPx - 1, 2, 2);

    // Target-Lock search gate (clipped strictly above horizon)
    if (track.lockGate) {
      const gx = track.lockGate.x * sx;
      const gy = track.lockGate.y * sy;
      const gr = track.lockGate.radius * sx;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, cw, horizonPx);
      ctx.clip();
      ctx.strokeStyle = track.lockGate.lost ? theme.horizon : theme.ray;
      ctx.globalAlpha = track.lockGate.lost ? 0.85 : 0.45;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(gx, gy, gr, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Tracked pen-top tactical reticle + kinematic trail + projected ray + live callout
    if (track.detected) {
      const tipX = track.tip.x * sx;
      const tipY = track.tip.y * sy;

      // Update short kinematic trail above horizon
      if (tipY < horizonPx) {
        this.hudTrail.push({ x: tipX, y: tipY });
        if (this.hudTrail.length > 20) this.hudTrail.shift();
      }

      // Draw tapering velocity telemetry tail (clipped above blindfold!)
      if (this.hudTrail.length >= 2) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, cw, horizonPx);
        ctx.clip();
        ctx.lineCap = 'round';
        for (let i = 1; i < this.hudTrail.length; i++) {
          const a = this.hudTrail[i - 1];
          const b = this.hudTrail[i];
          if (Math.hypot(b.x - a.x, b.y - a.y) > 90) continue;
          const frac = i / this.hudTrail.length;
          ctx.strokeStyle = theme.ray;
          ctx.globalAlpha = frac * 0.55;
          ctx.lineWidth = 1 + frac * 1.4;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
        ctx.restore();
      }

      if (this.showLever && kin.valid && kin.projCam) {
        const projX = kin.projCam.x * sx;
        const projY = kin.projCam.y * sy;
        ctx.save();
        ctx.strokeStyle = theme.ray;
        ctx.globalAlpha = kin.penDown ? 0.85 : 0.35;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(tipX, tipY);
        ctx.lineTo(projX, projY);
        ctx.stroke();
        ctx.restore();

        ctx.strokeStyle = theme.ray;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(projX, projY, 4.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Machined [ + ] target-acquisition corner brackets around locked pen top
      const br = track.targetLocked ? 12 : 14;
      const bArm = 5;
      ctx.strokeStyle = theme.horizon;
      ctx.lineWidth = 1.75;
      ctx.beginPath();
      ctx.moveTo(tipX - br, tipY - br + bArm); ctx.lineTo(tipX - br, tipY - br); ctx.lineTo(tipX - br + bArm, tipY - br);
      ctx.moveTo(tipX + br - bArm, tipY - br); ctx.lineTo(tipX + br, tipY - br); ctx.lineTo(tipX + br, tipY - br + bArm);
      ctx.moveTo(tipX - br, tipY + br - bArm); ctx.lineTo(tipX - br, tipY + br); ctx.lineTo(tipX - br + bArm, tipY + br);
      ctx.moveTo(tipX + br - bArm, tipY + br); ctx.lineTo(tipX + br, tipY + br); ctx.lineTo(tipX + br, tipY + br - bArm);
      ctx.stroke();

      // Precision center pip
      ctx.fillStyle = theme.horizon;
      ctx.fillRect(tipX - 1.5, tipY - 1.5, 3, 3);

      // Compact live telemetry HUD callout beside reticle
      const degStr = Number.isFinite(track.angleDeg) ? ` θ${track.angleDeg >= 0 ? '+' : ''}${track.angleDeg.toFixed(0)}°` : '';
      const tag = `${track.targetLocked ? 'LCK' : 'TRK'} ${track.confidence}%${degStr}`;
      ctx.font = '600 10px "JetBrains Mono", "SF Mono", ui-monospace, monospace';
      const tw = ctx.measureText(tag).width + 10;
      const tx = tipX + br + 8 + tw < cw - 6 ? tipX + br + 8 : Math.max(6, tipX - br - 8 - tw);
      const ty = Math.max(18, Math.min(horizonPx - 10, tipY - 6));
      ctx.fillStyle = 'rgba(12, 16, 22, 0.84)';
      ctx.fillRect(tx, ty - 11, tw, 15);
      ctx.strokeStyle = 'rgba(120, 210, 230, 0.45)';
      ctx.lineWidth = 1;
      ctx.strokeRect(tx, ty - 11, tw, 15);
      ctx.fillStyle = theme.ray;
      ctx.fillText(tag, tx + 5, ty);
    } else if (this.hudTrail.length > 0) {
      this.hudTrail.length = 0;
    }
    if (activeVideo) this.drawLockZoom(ctx, cw, horizonPx, activeVideo, this.directHd, this.vision.config.blindfoldRatio, track.tip ? track.tip.x * sx : 0, track.tip ? track.tip.y * sy : 1e9);
  }

  renderPassageCanvas() {
    const hasWriting = this.kinematics.hasAnyWriting();
    this.traceEmptyHint.classList.toggle('hidden', hasWriting);
    this.updateLineCounter();

    const containerW = this.notebookScroll.clientWidth || 680;
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const theme = this.getCanvasTheme();

    this.kinematics.renderPassageToCanvas(this.traceCanvas, {
      source: this.traceView,
      showAirTrails: this.showAirTrails,
      colorByTime: this.colorByTime,
      lineHeightPx: containerW < 460 ? 74 : 86,
      minLines: 4,
      padX: 40,
      padTop: 20,
      padBottom: 20,
      inkWidth: 2.4,
      cssWidth: containerW,
      dpr,
      theme,
    });
  }

  async runLocalDecoder() {
    const useNeural = $('chkUseNeuralCtc')?.checked !== false;
    if (useNeural) {
      const hasStereo = this.kinematics.lines.some((l) => l.mode === 'stereo' && l.samples?.length >= 4);
      await this.ensureNeuralReady(hasStereo ? 'stereo' : 'mono');
      const stereoCalib = this.stereoCalibModel || this.lastStereoCalibModel || null;
      const zThreshMm = stereoCalib?.zThreshMm ?? 1.0;
      const cam1Size = this.video?.videoWidth ? { width: this.video.videoWidth, height: this.video.videoHeight } : undefined;
      const flat = hasStereo ? this.kinematics.lines.filter((l) => l.mode !== 'stereo' && l.samples?.length >= 4).map((l) => l.number) : [];
      if (flat.length > 0) this.showToast(`Line ${flat.join(', ')} was written without 3D, so it is not part of this reading.`, 8000);
      const neuralRes = await this.neuralRecognizer.decodeKinematics(this.kinematics, { zThreshMm, cam1Size, stereoCalib });
      this.updateNeuralStatusNote();
      if (neuralRes) return neuralRes;
    }
    const passageLines = this.kinematics.getPassageLines('projected');
    const legacy = this.recognizer.decodePassage(passageLines);
    return { ...legacy, engine: 'template' };
  }

  async readPassage() {
    if (!this.kinematics.hasAnyWriting()) return this.showToast('Record some writing first.');

    const myDecodeToken = ++this.decodeToken;
    const useNeon = $('chkUseNeon').checked;
    const badgeEl = $('transcriptSourceBadge');
    const metaEl = $('transcriptMeta');
    const outEl = $('transcriptOutput');
    const secEl = $('transcriptSecondary');
    const skelEl = $('transcriptSkeleton');

    badgeEl.classList.remove('warn');
    this.closeWordPicker();

    if (!useNeon) {
      let localRes;
      try {
        localRes = await this.runLocalDecoder();
      } catch {
        const passageLines = this.kinematics.getPassageLines('projected');
        localRes = { ...this.recognizer.decodePassage(passageLines), engine: 'template' };
      }
      if (myDecodeToken !== this.decodeToken) return;
      this.lastLocalResult = localRes;
      const isNeural = localRes.engine === 'neural-ctc';

      skelEl.classList.add('hidden');
      outEl.classList.remove('hidden', 'transcript-placeholder');
      const isLowConf = isNeural && Boolean(localRes.lowConfidence);
      const scoreStr =
        isNeural && Number.isFinite(localRes.beamScorePerChar)
          ? ` · score ${localRes.beamScorePerChar >= 0 ? '+' : ''}${localRes.beamScorePerChar.toFixed(2)}`
          : '';
      const hasWordTokens =
        isNeural &&
        Boolean(localRes.text) &&
        Array.isArray(localRes.lineResults) &&
        localRes.lineResults.some((lr) => Array.isArray(lr.words) && lr.words.length > 0);
      if (hasWordTokens) {
        this.renderInteractiveTranscript(localRes, isLowConf);
      } else {
        this.activeTranscriptLines = null;
        outEl.textContent = localRes.text
          ? isLowConf
            ? `(Unreadable / low confidence — best guess: ${localRes.text})`
            : localRes.text
          : '(No letters detected)';
      }
      $('btnCopyText')?.classList.toggle('hidden', !localRes.text || isLowConf);
      $('btnSendCorrectedToFt')?.classList.toggle('hidden', !localRes.text);
      badgeEl.textContent = isLowConf
        ? 'Low Confidence'
        : isNeural
          ? localRes.modelMode === 'stereo'
            ? 'Local 3D Stereo CTC'
            : 'Local Neural CTC'
          : 'Offline Matcher';
      badgeEl.classList.toggle('warn', isLowConf);
      badgeEl.classList.remove('hidden');
      const msStr = isNeural && localRes.elapsedMs ? ` · ${localRes.elapsedMs}ms` : '';
      const flaggedCount = hasWordTokens
        ? this.activeTranscriptLines.reduce((acc, ln) => acc + ln.words.filter((w) => w.flagged).length, 0)
        : 0;
      const flagStr = flaggedCount > 0 ? ` · ${flaggedCount} uncertain (tap to fix)` : '';
      metaEl.textContent = `${localRes.lineResults.length} line${localRes.lineResults.length === 1 ? '' : 's'} · ${localRes.confidence}%${scoreStr}${msStr}${flagStr}`;
      const secLines = [];
      if (isLowConf) {
        secLines.push('Confidence is below threshold — check pen lock, lighting, and calibration (or save to Fine-Tuning Deck to adapt to your writing).');
      }
      if (isNeural && localRes.rawText && localRes.rawText !== localRes.text) {
        secLines.push(`Raw CTC (no word list): ${localRes.rawText.replace(/\n/g, ' / ')}`);
      }
      if (secLines.length > 0) {
        secEl.textContent = secLines.join('\n');
        secEl.classList.remove('hidden');
      } else {
        secEl.classList.add('hidden');
      }
      return;
    }

    const btn = $('btnReadPassage');
    btn.disabled = true;
    btn.textContent = 'Reading…';
    badgeEl.textContent = 'Gemini 4 Neon';
    badgeEl.classList.remove('hidden');
    metaEl.textContent = 'Analyzing strokes…';
    outEl.classList.add('hidden');
    secEl.classList.add('hidden');
    skelEl.classList.remove('hidden');

    // Run local neural CTC and Gemini 4 Neon IN PARALLEL so Neon never waits for the local Worker!
    const localPromise = this.runLocalDecoder().catch(() => ({
      text: '',
      rawText: '',
      confidence: 0,
      lineResults: [],
      engine: 'template',
    }));

    try {
      const sheetUrl = this.kinematics.exportPassageSheetDataUrl({
        source: this.traceView,
        showAirTrails: this.showAirTrails,
        colorByTime: this.colorByTime,
        mode: this.vision.config.mode,
      });
      const [neonRes, localRes] = await Promise.all([
        decodePassageWithNeon({
          model: $('selNeonModel').value,
          sheetDataUrl: sheetUrl,
          stats: this.kinematics.getStats(),
        }),
        localPromise,
      ]);
      // Discard stale in-flight response if user started a newer recording, cleared, or decoded again!
      if (myDecodeToken !== this.decodeToken) return;

      this.lastLocalResult = localRes;
      this.lastAiResult = neonRes;
      const isNeural = localRes.engine === 'neural-ctc';
      const secs = neonRes.durationSeconds ? ` · ${neonRes.durationSeconds.toFixed(1)}s` : '';
      skelEl.classList.add('hidden');
      outEl.classList.remove('hidden', 'transcript-placeholder');
      this.activeTranscriptLines = null;
      outEl.textContent = neonRes.passage || '(Could not read strokes clearly)';
      $('btnCopyText')?.classList.toggle('hidden', !neonRes.passage);
      $('btnSendCorrectedToFt')?.classList.toggle('hidden', !neonRes.passage);
      metaEl.textContent = `${neonRes.confidence}% confidence${secs}`;

      const notes = [];
      if (neonRes.notes) notes.push(neonRes.notes);
      if (localRes.text) {
        const prefix = isNeural ? `Local Neural CTC (${localRes.elapsedMs}ms)` : 'Offline baseline';
        notes.push(`${prefix}: ${localRes.text.replace(/\n/g, ' / ')}`);
      }
      if (notes.length > 0) {
        secEl.textContent = notes.join('\n');
        secEl.classList.remove('hidden');
      }
    } catch (err) {
      const localRes = await localPromise;
      if (myDecodeToken !== this.decodeToken) return;
      this.lastLocalResult = localRes;
      const isNeural = localRes.engine === 'neural-ctc';
      skelEl.classList.add('hidden');
      outEl.classList.remove('hidden', 'transcript-placeholder');
      badgeEl.textContent = isNeural ? 'Local Neural Fallback' : 'Offline Fallback';
      metaEl.textContent = 'Neon unavailable';
      const hasWordTokens =
        isNeural &&
        Boolean(localRes.text) &&
        Array.isArray(localRes.lineResults) &&
        localRes.lineResults.some((lr) => Array.isArray(lr.words) && lr.words.length > 0);
      if (hasWordTokens) {
        this.renderInteractiveTranscript(localRes, Boolean(localRes.lowConfidence));
      } else {
        this.activeTranscriptLines = null;
        outEl.textContent = localRes.text || '(No letters detected)';
      }
      $('btnCopyText')?.classList.toggle('hidden', !localRes.text);
      $('btnSendCorrectedToFt')?.classList.toggle('hidden', !localRes.text);
      secEl.textContent = err.message;
      secEl.classList.remove('hidden');
    } finally {
      if (myDecodeToken === this.decodeToken) {
        btn.disabled = !this.kinematics.hasAnyWriting();
        btn.innerHTML = 'Read Passage <kbd>D</kbd>';
      }
    }
  }

  // ─── Interactive Word-Level Tsallis Uncertainty & Top-5 Picker (A7) ─────

  getCurrentTranscriptText() {
    if (Array.isArray(this.activeTranscriptLines) && this.activeTranscriptLines.length > 0) {
      return this.activeTranscriptLines
        .map((ln) => ln.words.map((w) => w.text).filter(Boolean).join(' '))
        .filter(Boolean)
        .join('\n')
        .trim();
    }
    return ($('transcriptOutput')?.textContent || '').trim();
  }

  closeWordPicker() {
    const pop = $('wordPickerPopover');
    if (pop) {
      pop.classList.add('hidden');
      pop.innerHTML = '';
    }
    document.querySelectorAll('#transcriptOutput .word-tok.word-active').forEach((el) => el.classList.remove('word-active'));
    this.activeWordPopover = null;
  }

  renderInteractiveTranscript(localRes, isLowConf = false) {
    const outEl = $('transcriptOutput');
    if (!outEl) return;
    this.activeTranscriptLines = (localRes.lineResults || []).map((lr) => {
      const words = Array.isArray(lr.words) && lr.words.length > 0
        ? lr.words.map((w) => ({
            text: String(w.text || ''),
            origText: String(w.text || ''),
            conf: Number.isFinite(w.conf) ? w.conf : 1,
            wcnProb: Number.isFinite(w.wcnProb) ? w.wcnProb : 1,
            flagged: Boolean(w.flagged),
            edited: false,
            alts: Array.isArray(w.alts) && w.alts.length > 0
              ? w.alts.map((a) => ({ text: String(a.text || ''), prob: Number(a.prob) || 0 }))
              : [{ text: String(w.text || ''), prob: 1 }],
          }))
        : String(lr.text || '')
            .trim()
            .split(/\s+/)
            .filter(Boolean)
            .map((tok) => ({
              text: tok,
              origText: tok,
              conf: 1,
              wcnProb: 1,
              flagged: false,
              edited: false,
              alts: [{ text: tok, prob: 1 }],
            }));
      return { lineNumber: lr.lineNumber, words };
    });
    this._paintTranscriptTokens(isLowConf);
  }

  _paintTranscriptTokens(isLowConf = false) {
    const outEl = $('transcriptOutput');
    if (!outEl || !Array.isArray(this.activeTranscriptLines)) return;
    outEl.innerHTML = '';
    if (isLowConf) {
      const note = document.createElement('div');
      note.className = 'status-mono';
      note.style.marginBottom = '4px';
      note.textContent = '(Low confidence — tap any word to inspect Top-5 alternatives)';
      outEl.appendChild(note);
    }
    this.activeTranscriptLines.forEach((ln, li) => {
      const lineDiv = document.createElement('div');
      lineDiv.className = 'transcript-line';
      ln.words.forEach((w, wi) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'word-tok';
        if (w.flagged && !w.edited) btn.classList.add('word-uncertain');
        if (w.edited) btn.classList.add('word-edited');
        btn.dataset.line = String(li);
        btn.dataset.word = String(wi);
        btn.textContent = w.text;
        btn.title = `Tsallis ${Math.round(w.conf * 100)}% · Beam ${Math.round(w.wcnProb * 100)}% — tap for alternatives`;
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          this.openWordPicker(li, wi, btn);
        });
        lineDiv.appendChild(btn);
      });
      outEl.appendChild(lineDiv);
    });
  }

  applyWordChoice(li, wi, chosenText) {
    const clean = String(chosenText || '').trim().toUpperCase();
    if (!clean || !this.activeTranscriptLines?.[li]?.words?.[wi]) return;
    const w = this.activeTranscriptLines[li].words[wi];
    w.text = clean;
    w.edited = clean !== w.origText;
    w.flagged = false;
    if (this.lastLocalResult) {
      if (this.lastLocalResult.lineResults?.[li]) {
        this.lastLocalResult.lineResults[li].text = this.activeTranscriptLines[li].words.map((x) => x.text).join(' ');
      }
      this.lastLocalResult.text = this.getCurrentTranscriptText();
    }
    this.closeWordPicker();
    this._paintTranscriptTokens(Boolean(this.lastLocalResult?.lowConfidence));
  }

  openWordPicker(li, wi, anchorBtn) {
    const pop = $('wordPickerPopover');
    const w = this.activeTranscriptLines?.[li]?.words?.[wi];
    if (!pop || !w) return;

    if (this.activeWordPopover && this.activeWordPopover.lineIdx === li && this.activeWordPopover.wordIdx === wi) {
      this.closeWordPicker();
      return;
    }
    this.closeWordPicker();
    this.activeWordPopover = { lineIdx: li, wordIdx: wi };
    anchorBtn?.classList.add('word-active');

    const head = document.createElement('div');
    head.className = 'word-picker-head';
    const meta = document.createElement('span');
    meta.textContent = `Top-5 candidates · Tsallis ${Math.round(w.conf * 100)}% · Beam ${Math.round(w.wcnProb * 100)}%`;
    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'btn btn-ghost btn-sm';
    closeBtn.textContent = 'Close';
    closeBtn.addEventListener('click', () => this.closeWordPicker());
    head.appendChild(meta);
    head.appendChild(closeBtn);

    const altsWrap = document.createElement('div');
    altsWrap.className = 'word-picker-alts';
    (w.alts || []).slice(0, 5).forEach((alt) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'word-alt-btn';
      if (alt.text === w.text) b.classList.add('selected');
      const txtSpan = document.createElement('span');
      txtSpan.textContent = alt.text;
      const probSpan = document.createElement('span');
      probSpan.className = 'word-alt-prob';
      probSpan.textContent = `${Math.round((alt.prob || 0) * 100)}%`;
      b.appendChild(txtSpan);
      b.appendChild(probSpan);
      b.addEventListener('click', () => this.applyWordChoice(li, wi, alt.text));
      altsWrap.appendChild(b);
    });

    const customRow = document.createElement('div');
    customRow.className = 'word-picker-custom';
    const inp = document.createElement('input');
    inp.type = 'text';
    inp.className = 'input';
    inp.value = w.text;
    inp.setAttribute('aria-label', 'Custom word correction');
    const applyBtn = document.createElement('button');
    applyBtn.type = 'button';
    applyBtn.className = 'btn btn-secondary btn-sm';
    applyBtn.textContent = 'Apply';
    const commitCustom = () => {
      if (inp.value.trim()) this.applyWordChoice(li, wi, inp.value);
    };
    applyBtn.addEventListener('click', commitCustom);
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        commitCustom();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        this.closeWordPicker();
      }
    });
    customRow.appendChild(inp);
    customRow.appendChild(applyBtn);

    pop.innerHTML = '';
    pop.appendChild(head);
    pop.appendChild(altsWrap);
    pop.appendChild(customRow);
    pop.classList.remove('hidden');
  }

  async copySheetToClipboard() {
    if (!this.kinematics.hasAnyWriting()) return;
    const dataUrl = this.kinematics.exportPassageSheetDataUrl({
      source: this.traceView,
      showAirTrails: this.showAirTrails,
      colorByTime: this.colorByTime,
      mode: this.vision.config.mode,
    });
    try {
      const res = await fetch(dataUrl);
      const blob = await res.blob();
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
      this.showToast('Copied passage image');
    } catch {
      this.downloadSheet();
    }
  }

  downloadSheet() {
    if (!this.kinematics.hasAnyWriting()) return;
    const dataUrl = this.kinematics.exportPassageSheetDataUrl({
      source: this.traceView,
      showAirTrails: this.showAirTrails,
      colorByTime: this.colorByTime,
      mode: this.vision.config.mode,
    });
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `pentop-passage-${Date.now()}.png`;
    a.click();
    this.showToast('Saved passage PNG');
  }

  async refreshPersonalSampleCount() {
    try {
      const res = await fetch('/api/training-samples', { headers: API_HEADERS });
      const data = await res.json();
      if (data.ok && $('ftSavedCount')) {
        $('ftSavedCount').textContent = `${data.count} personal sample${data.count === 1 ? '' : 's'} saved (aim for 20–50)`;
        if ($('hudFtSaved')) $('hudFtSaved').textContent = `${data.count} saved`;
      }
    } catch {
      // Ignore offline
    }
  }

  async savePersonalTrainingSample() {
    if (this.savingSample) return; // a second click must not save the line twice
    this.savingSample = true;
    const lockIds = ['btnRecord', 'btnClear', 'btnFtPrevPrompt', 'btnFtNextPrompt', 'btnFtRow1', 'selFtSet', 'btnFtSaveSample', 'btnHudFtPrev', 'btnHudFtNext', 'selHudFtSet', 'btnHudFtSave'];
    for (const id of lockIds) {
      if ($(id)) $(id).disabled = true;
    }
    try {
      await this._savePersonalTrainingSample();
    } finally {
      this.savingSample = false;
      for (const id of lockIds.slice(2)) {
        if ($(id)) $(id).disabled = false;
      }
      if ($('btnRecord')) $('btnRecord').disabled = !this.running;
      this.updateActionButtons(true);
    }
  }

  /** Reasons why the filmed takes are not complete (empty when all is well). */
  takeProblems(takes) {
    const out = takes.length === 0 && this.kinematics.hasAnyWriting() ? ['this line was not filmed'] : [];
    takes.forEach((take, i) => {
      const say = (m) => out.push(takes.length > 1 ? `take ${i + 1}: ${m}` : m);
      take.problems.forEach(say);
      for (const cam of this.stereoEnabled ? ['cam1', 'cam2'] : ['cam1']) {
        const c = take.cams[cam];
        if (!c) say(`${cam} was not running`);
        else if (!c.clip && c.chunks.length === 0) { if (!take.problems.some((p) => p.includes(cam))) say(`${cam} has no video`); }
        else if (!c.rows.length || take.stopMs - c.rows[c.rows.length - 1][0] > 1000) say(`${cam} stopped sending frames`);
      }
    });
    return out;
  }

  /** Prune bloated frame `rows` from failed or superseded calibration retry steps, keeping clip/result/error. */
  compactCalibRecord(rec) {
    if (!rec || !Array.isArray(rec.steps)) return rec;
    const lastOkByStep = new Map();
    rec.steps.forEach((st, idx) => {
      if (st?.result === 'ok') lastOkByStep.set(st.step, idx);
    });
    return {
      ...rec,
      steps: rec.steps.map((st, idx) => {
        const isFinalOk = st?.result === 'ok' && lastOkByStep.get(st.step) === idx;
        if (isFinalOk || !st?.take || !st.take.cams) return st;
        const compactCams = {};
        for (const [cam, c] of Object.entries(st.take.cams)) {
          compactCams[cam] = { clip: c?.clip || null };
        }
        return {
          step: st.step,
          result: st.result,
          take: {
            ...(st.take.error ? { error: st.take.error } : {}),
            cams: compactCams,
          },
        };
      }),
    };
  }

  async _savePersonalTrainingSample() {
    const savedSet = this.ftSet;
    const savedIdx = this.ftPromptIdx;
    const text = ($('inpFtPrompt')?.value || '').trim();
    if (!text) return this.showToast('Enter the sentence you wrote first.');
    if (this.kinematics.recording) {
      this.toggleRecording();
    }
    const takes = await Promise.all(this.sampleTakes);
    const wantVideo = this.source === 'webcam' && Boolean($('chkFtSaveVideo')?.checked);
    const problems = wantVideo ? this.takeProblems(takes) : [];
    if (problems.length > 0) {
      return this.showToast(`NOT saved: ${problems.join('; ')}. Press Clear (C) and write the line again, or untick the video box to save it without video.`, 15000);
    }

    const lines = [];
    const rawLines = [];
    const stereoRawLines = [];
    const packRaw = (arr) =>
      arr.map((s) => ({
        t: Number(s.t.toFixed(2)), // whole ms and 4-digit angles changed what the models read back
        x: Number(s.x.toFixed(3)),
        y: Number(s.y.toFixed(3)),
        ux: Number(s.ux.toFixed(6)),
        uy: Number(s.uy.toFixed(6)),
        v: s.valid ? 1 : 0,
        c: Math.round(s.confidence ?? 0),
        ...(s.valid && s.angleValid === false ? { av: 0 } : {}), // barrel angle failed: ux, uy are old values
      }));

    for (const line of this.kinematics.lines) {
      if (!line.samples || line.samples.length < 6) continue;
      const isStereoLine = line.mode === 'stereo';
      const pts = this.kinematics.getProcessedLinePoints(line, 'projected', {
        forNeural: true,
        ignoreCalibration: !isStereoLine,
      });
      const compact = pts.map((p) => {
        const pt = {
          x: Number(p.x.toFixed(7)),
          y: Number(p.y.toFixed(7)),
          ux: Number((Number.isFinite(p.ux) ? p.ux : 0).toFixed(6)),
          uy: Number((Number.isFinite(p.uy) ? p.uy : 1).toFixed(6)),
          t: Number(p.t.toFixed(2)),
          penDown: Boolean(p.penDown),
          gap: Boolean(p.gap),
        };
        if (isStereoLine && Number.isFinite(p.xMm) && Number.isFinite(p.yMm)) {
          pt.xMm = Number(p.xMm.toFixed(4));
          pt.yMm = Number(p.yMm.toFixed(4));
          pt.zMm = Number((p.zMm ?? 0).toFixed(4));
          pt.zValid = Boolean(p.zValid);
          if (Number.isFinite(p.dxPage) && Number.isFinite(p.dyPage) && Number.isFinite(p.dzPage)) {
            pt.dxPage = Number(p.dxPage.toFixed(6));
            pt.dyPage = Number(p.dyPage.toFixed(6));
            pt.dzPage = Number(p.dzPage.toFixed(6));
          }
          if (Number.isFinite(p.missMm)) {
            pt.missMm = Number(p.missMm.toFixed(3));
          }
        }
        return pt;
      });
      // Also preserve raw Cam-1 normalized camera-space (tx, ty, ux, uy, t) so stereo samples hold a genuine 1-cam track!
      const hasStereoSegs = isStereoLine && Array.isArray(line._stereoSegments) && line._stereoSegments.length > 0;
      let mergedCam1 = null;
      let mergedCam2 = null;
      if (hasStereoSegs) {
        mergedCam1 = [];
        mergedCam2 = [];
        for (const seg of line._stereoSegments) {
          if (Array.isArray(seg.cam1)) mergedCam1.push(...seg.cam1);
          if (Array.isArray(seg.cam2)) mergedCam2.push(...seg.cam2);
        }
      }
      const w1Norm = Math.max(1, Number(this.video?.videoWidth || this.stereoCalibModel?.cam1?.w || 1280));
      let cam1ForRaw = mergedCam1;
      if (mergedCam1 && mergedCam1.length > 0 && compact.length >= 2) {
        const validCompact = compact.filter((p) => !p.gap);
        if (validCompact.length >= 2) {
          const dt0 = Number(line._stereoSegments?.[0]?.dt0Ms ?? this.stereoReconstructor?.dt0Ms ?? this.stereoCalibModel?.dt0Ms ?? 0);
          const tLo = validCompact[0].t - dt0 - 25;
          const tHi = validCompact[validCompact.length - 1].t - dt0 + 25;
          const c1First = mergedCam1[0].t;
          const c1Last = mergedCam1[mergedCam1.length - 1].t;
          if (this.kinematics.lines.length > 1 || c1First < tLo - 60 || c1Last > tHi + 60) {
            const clipped = mergedCam1.filter((s) => s.t >= tLo && s.t <= tHi);
            if (clipped.length >= 6) cam1ForRaw = clipped;
          }
        }
      }
      const rawCompact =
        cam1ForRaw && cam1ForRaw.length > 0
          ? cam1ForRaw.map((s) =>
              s.valid
                ? {
                    tx: Number((s.x / w1Norm).toFixed(7)),
                    ty: Number((s.y / w1Norm).toFixed(7)),
                    ux: Number((s.ux ?? 0).toFixed(6)),
                    uy: Number((s.uy ?? 1).toFixed(6)),
                    av: s.angleValid !== false,
                    t: Number((s.t ?? 0).toFixed(2)),
                    gap: false,
                  }
                : {
                    tx: 0,
                    ty: 0,
                    ux: 0,
                    uy: 1,
                    av: false,
                    t: Number((s.t ?? 0).toFixed(2)),
                    gap: true,
                  }
            )
          : line.samples.map((s) => ({
              tx: Number((s.tx ?? 0).toFixed(7)),
              ty: Number((s.ty ?? 0).toFixed(7)),
              ux: Number((s.ux ?? 0).toFixed(6)),
              uy: Number((s.uy ?? 1).toFixed(6)),
              av: s.angleValid !== false,
              t: Number((s.t ?? 0).toFixed(2)),
              gap: Boolean(s.gap),
            }));
      if (compact.length >= 6) {
        lines.push(compact);
        rawLines.push(rawCompact);
        if (mergedCam1 && mergedCam2) {
          stereoRawLines.push({ cam1: packRaw(mergedCam1), cam2: packRaw(mergedCam2) });
        }
      }
    }
    if (lines.length === 0) return this.showToast('Record yourself writing the prompt first.');

    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const rand = Math.floor(Math.random() * 900 + 100);
    const sampleId = `${stamp}-${rand}`;

    try {
      // Wait for any in-flight calibration step uploads (e.g. Step 4 vert clip) so every sample holds all 4 steps
      if (this.calibUploadJobs?.length) {
        const pendingJobs = this.calibUploadJobs.slice();
        await Promise.allSettled(pendingJobs);
        this.calibUploadJobs = this.calibUploadJobs.filter((j) => !pendingJobs.includes(j));
      }
      // Upload each take's clips; `clips` keeps the first take's names, `captureMeta.takes` lists every take with its frame times
      const clips = {};
      const savedTakes = [];
      for (let i = 0; i < takes.length; i++) {
        savedTakes.push(await this.uploadTake(takes[i], `sample-${sampleId}${i ? `-take${i + 1}` : ''}`, wantVideo));
      }
      for (const cam of ['cam1', 'cam2']) {
        const first = savedTakes.find((k) => k.cams[cam]?.clip);
        if (first) clips[cam] = first.cams[cam].clip;
      }

      const hasStereoLines = lines.some((l) => l.some((p) => Number.isFinite(p.xMm)));
      const calibModelForSave = this.stereoCalibModel || this.lastStereoCalibModel;
      const stereoExtra = {};
      if (hasStereoLines || (this.stereoEnabled && this.stereoCalibModel)) {
        if (stereoRawLines.length > 0) stereoExtra.stereoRawLines = stereoRawLines;
        // Persist FULL calibration model (R, t, K1, K2, du2Px, effective dt0Ms, dt0DriftMs, bumpRecoveries, tRead1/2, Lu, scaleMm, p0, ex, ey, np, zThreshMm, etc.)
        if (calibModelForSave) {
          const savedCalib = JSON.parse(JSON.stringify(calibModelForSave));
          const driftMs =
            this.stereoCalibModel && this.stereoReconstructor?.calib === this.stereoCalibModel
              ? this.stereoReconstructor.getClockDriftMs()
              : Number(savedCalib.dt0DriftMs || 0);
          if (Number.isFinite(driftMs) && Math.abs(driftMs) > 1e-6) {
            savedCalib.dt0Ms = Number(((savedCalib.dt0Ms ?? 0) + driftMs).toFixed(4));
            savedCalib.dt0DriftMs = Number(driftMs.toFixed(4));
          } else {
            savedCalib.dt0DriftMs = 0;
          }
          stereoExtra.stereoCalib = savedCalib;
        }
      }

      const normText = normPromptText(text);
      const deckIdx = PERSONAL_FT_PROMPTS.findIndex((p) => normPromptText(p) === normText);
      const letterMatchIdx = LETTER_SHEET_ROWS.findIndex((r) => normPromptText(r) === normText);
      // A letter row stays one when its text was corrected; a sentence of the deck never becomes one
      const letterIdx = letterMatchIdx >= 0 ? letterMatchIdx : savedSet === 'letters' && deckIdx < 0 ? savedIdx : -1;
      const cam1Track = this.stream?.getVideoTracks?.()[0];
      const cam2Track = this.stereoStream?.getVideoTracks?.()[0];
      const rawCalibForMeta = this.stereoCalibModel || hasStereoLines ? (this.calibRecord || this.calibPending) : this.calibPending;
      const captureMeta = {
        clock: 'performance.now of the page, ms; clip frame times count from the first filmed frame',
        timeOriginMs: performance.timeOrigin,
        takes: savedTakes,
        ...(this.stereoEnabled || hasStereoLines ? { calibration: this.compactCalibRecord(rawCalibForMeta) } : {}),
        cam1: {
          label: cam1Track?.label || null,
          width: this.video?.videoWidth || null,
          height: this.video?.videoHeight || null,
          measuredFps: this.measuredFps || null,
          blindfoldRatio: Number(this.vision.config.blindfoldRatio.toFixed(4)),
          lock: this.cam1LockInfo,
          settings: cam1Track?.getSettings?.() || null,
        },
        ...(this.stereoEnabled || hasStereoLines
          ? {
              cam2: {
                label: cam2Track?.label || null,
                width: this.stereoVideo?.videoWidth || null,
                height: this.stereoVideo?.videoHeight || null,
                measuredFps: this.stereoMeasuredFps || null,
                blindfoldRatio: Number(this.stereoBlindfoldRatio.toFixed(4)),
                lock: this.cam2LockInfo,
                settings: cam2Track?.getSettings?.() || null,
              },
            }
          : {}),
      };
      const appMeta = {
        appVersion: APP_VERSION,
        modelVersion: this.neuralRecognizer.meta?.version || null,
        modelMode: this.neuralRecognizer.activeMode || (hasStereoLines || (this.stereoEnabled && this.stereoCalibModel) ? 'stereo' : 'mono'),
        modelInFeatures: this.neuralRecognizer.meta?.inFeatures || null,
        userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : null,
      };

      const res = await fetch('/api/training-sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...API_HEADERS },
        body: JSON.stringify({
          sampleId,
          text,
          // From the text itself: the field can be edited, for example to repeat an earlier line
          ...(letterIdx >= 0 ? { set: 'letters', letterRow: letterIdx + 1, letterSplit: LETTER_SHEET_TEST.has(letterIdx) ? 'test' : 'train' } : {}),
          ...(deckIdx >= 0 ? { promptIndex: deckIdx + 1, promptSplit: isSealedFtPrompt(text) ? 'eval' : 'train' } : {}),
          lines,
          rawLines,
          ...stereoExtra,
          captureMeta,
          appMeta,
          ...(clips.cam1 || clips.cam2 ? { clips } : {}),
          source: hasStereoLines || (this.stereoEnabled && this.stereoCalibModel) ? 'stereo-3d' : this.source,
          calibrated: this.kinematics.calibration.isCalibrated,
          leverLengthPx: this.kinematics.config.leverLengthPx,
          cameraAngleDeg: this.kinematics.config.cameraElevationDeg,
          mirrorX: this.kinematics.config.mirrorX,
          invertY: this.kinematics.config.invertY,
          notebookPose: this.notebookPose,
          yGain: this.kinematics.config.yGain,
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data?.error || 'Save failed');
      const sounds = savedTakes.map((k) => k.sound).filter(Boolean), mute = sounds.find((k) => k.note || !k.clip);
      if (sounds.length > 0) this.setStatus(mute ? `Saved, sound ${mute.clip ? 'incomplete' : 'missing'}: ${mute.note || 'nothing was recorded'}` : 'Saved with sound', 'ready');
      $('ftSavedCount').textContent = `${data.count} personal sample${data.count === 1 ? '' : 's'} saved (aim for 20–50)`;
      if ($('hudFtSaved')) $('hudFtSaved').textContent = `${data.count} saved`;
      const slippedTake = savedTakes.find((k) => k.offTrack);
      const clipNote = clips.cam1 && clips.cam2 ? ' + Cam 1/2 videos' : clips.cam1 ? ' + Cam 1 video' : ' WITHOUT video';
      const multiLineWarn = !text.includes('\n') && lines.length > 1
        ? ` (split into ${lines.length} rows — training will stitch horizontally)`
        : '';
      if (slippedTake) {
        const mm = Number.isFinite(slippedTake.worstMissMm) ? `${slippedTake.worstMissMm.toFixed(1)} mm` : '> 2.5 mm';
        this.showToast(`Saved sample #${data.count}, BUT tracking slipped (${mm}) — check_sample/tuning will reject it. Recalibrate and record this prompt again!`, 15000);
      } else {
        this.showToast(`Saved sample #${data.count}${clipNote} ("${text}")${multiLineWarn}`, multiLineWarn ? 8000 : 4000);
      }
      // Advance prompt & clear sheet cleanly (keep the same prompt ready if tracking slipped so you can redo it!)
      const shownIdx = savedSet === 'letters' ? letterIdx : deckIdx;
      if (slippedTake) this.showFtPrompt(savedIdx);
      else if (shownIdx < 0 || shownIdx === savedIdx) this.showFtPrompt(savedIdx + 1);
      else this.showFtPrompt(savedIdx); // a repeated line: go back to where the deck was
      this.clearPassage();
    } catch (err) {
      this.showToast(`Could not save sample: ${err.message}. Nothing is lost yet: press Save Sample again.`, 15000);
    }
  }

  async logCurrentTrial() {
    const stats = this.kinematics.getStats();
    if (stats.totalPoints < 2) return this.showToast('Record a passage first.');
    if (!this.lastLocalResult) {
      this.lastLocalResult = await this.runLocalDecoder();
    }

    const trial = this.logger.addTrial({
      groundTruth: $('secretTruthInput').value,
      localText: this.lastLocalResult ? (this.lastLocalResult.text ?? '') : null,
      aiText: this.lastAiResult ? (this.lastAiResult.passage ?? '') : null,
      sourceType: this.source,
      visionMode: this.vision.config.mode,
      penUpMode: this.kinematics.config.penUpMode,
      leverLengthPx: this.kinematics.config.leverLengthPx,
      calibrated: this.kinematics.calibration.isCalibrated,
      lineCount: stats.lineCount,
      strokeCount: stats.strokeCount,
    });

    this.renderExperimentLog();
    const m = trial.neonMetrics || trial.offlineMetrics;
    const accMsg = m ? `CER ${m.cer}% · WER ${m.wer}%` : 'unlabeled';
    this.showToast(`Logged Trial #${trial.id} (${accMsg})`);
  }

  renderExperimentLog() {
    const summary = this.logger.getSummary();
    $('sumTrials').textContent = String(summary.totalTrials);
    $('sumNeonRates').textContent = summary.neon
      ? `${summary.neon.cer}% / ${summary.neon.wer}%`
      : '—';
    $('sumOfflineRates').textContent = summary.offline
      ? `${summary.offline.cer}% / ${summary.offline.wer}%`
      : '—';

    const badge = $('drawerTrialBadge');
    badge.textContent = String(summary.totalTrials);
    badge.classList.toggle('hidden', summary.totalTrials === 0);

    const list = $('trialList');
    if (this.logger.trials.length === 0) {
      list.innerHTML = '<p class="drawer-desc">No trials recorded yet.</p>';
      return;
    }

    list.innerHTML = '';
    for (const t of this.logger.trials) {
      const card = document.createElement('div');
      card.className = 'trial-item';
      const neonStr = t.neonMetrics ? `Neon CER ${t.neonMetrics.cer}%` : '';
      const offStr = t.offlineMetrics ? `Off CER ${t.offlineMetrics.cer}%` : '';
      const rateStr = [neonStr, offStr].filter(Boolean).join(' · ') || 'unlabeled';
      card.innerHTML = `
        <div class="trial-top">
          <span class="mono">#${t.id} · ${t.lineCount}L · ${t.sourceType}</span>
          <span class="mono">${rateStr}</span>
        </div>
        <div class="trial-text"><strong>Truth:</strong> ${this.escapeHtml(t.groundTruth)}</div>
        <div class="trial-text"><strong>Neon:</strong> ${this.escapeHtml(t.aiText)}</div>
        <div class="trial-text"><strong>Offline:</strong> ${this.escapeHtml(t.localText)}</div>
      `;
      list.appendChild(card);
    }
  }

  renderCustomTemplates() {
    const list = $('customTplList');
    const templates = this.recognizer.customTemplates;
    $('customTplCount').textContent = `${templates.length} saved letter${templates.length === 1 ? '' : 's'}`;
    list.innerHTML = '';
    for (const tpl of templates) {
      const chip = document.createElement('span');
      chip.className = 'tpl-chip';
      chip.innerHTML = `${this.escapeHtml(tpl.label)} <button type="button" aria-label="Delete">×</button>`;
      chip.querySelector('button').addEventListener('click', () => {
        this.recognizer.deleteCustomTemplate(tpl.id);
        this.renderCustomTemplates();
      });
      list.appendChild(chip);
    }
  }

  exportCsv() {
    if (this.logger.trials.length === 0) return this.showToast('Log a trial first.');
    const csv = this.logger.exportCsv();
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `pentop-passages-${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    this.showToast('Exported CSV');
  }

  escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  /** One line before recording: ready, or what is still wrong. Checked once a second; never blocks anything. */
  updateReadyLine(nowMs) {
    const el = $('stereoReadyLine');
    if (!el || this.stereoCalib.capturing) return;
    const bad = [], hint = [], cams = [['MacBook', this.directHd, this.video, this.measuredFps, 24, 24], ['iPhone', this.stereoTracker, this.stereoVideo, this.stereoMeasuredFps, 40, 32]];
    for (const [name, tracker, video, fps, minSent, minSeen] of cams) {
      const age = nowMs - (name === 'iPhone' ? this.stereoFpsTimestamps : this.fpsTimestamps).at(-1);
      if (!(age < 1000)) { bad.push(name === 'iPhone' ? 'iPhone: no picture (is it unlocked, in a call, or unplugged?)' : 'MacBook: no picture'); continue; }
      if (video?.srcObject?.getVideoTracks?.()[0]?.getSettings?.().backgroundBlur) bad.push(`${name}: Portrait is on (green camera icon in the menu bar)`);
      if (!tracker.active) { bad.push(`${name}: click the pen top`); continue; }
      if (tracker.lost) bad.push(`${name}: pen lost`);
      if ((video?.videoWidth || 0) < 1280) bad.push(`${name}: picture is only ${video?.videoWidth || 0} px wide`);
      const sent = name === 'iPhone' ? Math.round(this.stereoCameraFps || fps) : fps;
      if (sent && sent < minSent) bad.push(`${name}: the camera gives only ${sent} pictures a second (more light?)`);
      else if (fps && fps < minSeen) bad.push(`${name}: this page keeps up with only ${fps} of ${sent} pictures a second (close other apps and tabs)`);
      if (tracker.marks < 4 && !(tracker.end?.C >= 20)) bad.push(`${name}: the pen top can hardly be told from what is behind it (more light, or a plain bright background)`);
      else if (tracker.marks < 12) hint.push(name);
    }
    if (!this.stereoCalibModel) bad.push('3D is not calibrated');
    else if (this.stereoCalibStale) bad.push(`${this.stereoCalibStale}: calibrate again`);
    else if (this.directHd.otherSpot || this.stereoTracker.otherSpot) bad.push('the pen was clicked at another spot than in the calibration: click again, or calibrate again');
    else if (this.calibrationDoubts?.(this.stereoCalibModel).length) bad.push('3D calibration is weak');
    if (this.missWatch?.bad) bad.push('tracking is off');
    const text = (bad.length ? `NOT READY: ${bad.join('; ')}.` : 'READY to record.') + (hint.length ? ` Tip: a strip of light tape around the pen, 1 cm below its top, holds the tracking better (${hint.join(' and ')}).` : '');
    if (el.textContent !== text) el.textContent = text;
    // A phone that stops in the middle of a line (call, unlocked) sends no frames, so nothing else would say it before Save
    const stopped = bad.find((b) => b.includes('no picture'));
    if (stopped && this.kinematics.recording) this.setStatus(`STOP: ${stopped}`, 'recording');
  }

  showToast(message, ms = 2800) {
    const el = $('toast');
    el.textContent = message;
    el.setAttribute('aria-hidden', 'false');
    el.classList.add('visible');
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => {
      el.classList.remove('visible');
      el.setAttribute('aria-hidden', 'true');
    }, ms);
  }

  // ─── Dual-Camera Stereo 3D (MacBook + iPhone Continuity Camera) ───────────

  toggleStereoMode(forceState = null) {
    const next = forceState !== null ? Boolean(forceState) : !this.stereoEnabled;
    if (!next && this.kinematics.recording) this.toggleRecording();
    this.stereoEnabled = next;
    $('btnToggleStereo')?.classList.toggle('active', next);
    if ($('btnToggleStereo')) {
      $('btnToggleStereo').textContent = next ? '3D Dual-Cam ON' : '+ 2nd Cam (3D)';
    }
    $('lensGrid')?.classList.toggle('stereo-active', next);
    this.stereoLensFrame?.classList.toggle('hidden', !next);
    $('stereoPanel')?.classList.toggle('hidden', !next);

    if (next) {
      this.refreshCameraList();
      requestAnimationFrame(() => {
        this.resizeOpticalCanvas();
        this.resizeStereoCanvas();
      });
    } else {
      this.stopStereoCamera();
      this.cancelStereoCalibWizard();
      requestAnimationFrame(() => this.resizeOpticalCanvas());
    }
  }

  async startStereoCamera() {
    this.stopStereoCamera();
    const myToken = ++this.stereoStartToken;
    const deviceId = $('selStereoCamera')?.value || this.stereoDeviceId;

    // Safari/WebKit dual-camera guard: detect if opening Cam 2 mutes or kills Cam 1's track!
    const primaryTrack = this.stream?.getVideoTracks?.()[0] || null;
    const onPrimaryDrop = () => {
      $('stereoSafariBanner')?.classList.remove('hidden');
      this.showToast('Camera 1 paused — use Chrome on macOS for dual-camera Continuity Stereo');
    };
    if (primaryTrack && primaryTrack.readyState === 'live') {
      primaryTrack.addEventListener('ended', onPrimaryDrop, { once: true });
      primaryTrack.addEventListener('mute', onPrimaryDrop, { once: true });
      setTimeout(() => {
        primaryTrack.removeEventListener('ended', onPrimaryDrop);
        primaryTrack.removeEventListener('mute', onPrimaryDrop);
      }, 2500);
    }

    try {
      const constraints = {
        width: { ideal: 1280, max: 1280 },
        height: { ideal: 720, max: 720 },
        frameRate: { ideal: 60 },
      };
      if (deviceId) constraints.deviceId = { exact: deviceId };
      const stream2 = await navigator.mediaDevices.getUserMedia({ video: constraints, audio: false });
      if (myToken !== this.stereoStartToken) {
        stream2.getTracks().forEach((t) => t.stop());
        return;
      }
      this.stereoStream = stream2;
      this.stereoVideo.srcObject = stream2;
      await this.stereoVideo.play();
      if (myToken !== this.stereoStartToken) {
        this.stopStereoCamera();
        return;
      }
      this.stereoRunning = true;
      clearInterval(this.readyTimer);
      this.readyTimer = setInterval(() => this.updateReadyLine(performance.now()), 1000); // on a timer: a stopped camera sends no frames
      this.stereoEmptyOverlay?.classList.add('hidden');
      $('btnStopStereoCam')?.classList.remove('hidden');
      $('stereoSafariBanner')?.classList.add('hidden');
      this.resizeStereoCanvas();
      await this.refreshCameraList();
      this.refreshIntrinsicsUI();
      this.saveRigSettings();
      this.showToast('Cam 2 live! Drag red line above paper & click pen top to lock.');
      const ltok = ++this.stereoLoopToken;
      if (!this.startCam2Worker(stream2, ltok)) {
        this.scheduleStereoFrame(ltok);
      }
    } catch (err) {
      this.showToast(`Could not start Cam 2: ${err.message}`);
    }
  }

  // ─── Per-Camera Lens Intrinsics (board_focal.py) ─────────────────────────

  normalizeCamLabel(label) {
    return String(label || '').trim().toLowerCase().replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)\s*$/i, '').replace(/\s+/g, ' ');
  }

  getCamLabelForSlot(slot) {
    const stream = slot === 'cam2' ? this.stereoStream : this.stream;
    const track = stream?.getVideoTracks?.()[0];
    return this.normalizeCamLabel(track?.label || '');
  }

  loadCamIntrinsicsMap() {
    try {
      const raw = localStorage.getItem(INTRINSICS_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : {};
      return parsed && typeof parsed === 'object' ? parsed : {};
    } catch {
      return {};
    }
  }

  getSavedCamIntrinsics(slot) {
    const map = this.loadCamIntrinsicsMap();
    const label = this.getCamLabelForSlot(slot);
    if (label && map[`label:${label}`]) return map[`label:${label}`];
    return map[slot] || null;
  }

  refreshIntrinsicsUI() {
    const slot = $('selIntrinsicsCam')?.value || 'cam1';
    const saved = this.getSavedCamIntrinsics(slot);
    const inp = $('inpIntrinsicsJson');
    const st = $('valIntrinsicsStatus');
    if (inp) inp.value = saved ? JSON.stringify(saved) : '';
    if (st) {
      if (saved) {
        const fr = Number.isFinite(saved.fovRatio) ? saved.fovRatio : (Number.isFinite(saved.f) && Number.isFinite(saved.w) ? saved.f / saved.w : null);
        const k1 = Number.isFinite(saved.k1) ? saved.k1 : 0;
        st.textContent = `${fr ? `f/w ${fr.toFixed(3)}` : 'Saved'}${k1 ? ` · k1 ${k1 >= 0 ? '+' : ''}${k1.toFixed(3)}` : ''}`;
      } else {
        st.textContent = slot === 'cam2' ? 'Default (0.701)' : 'Default (0.785)';
      }
    }
  }

  saveIntrinsicsFromUI() {
    const slot = $('selIntrinsicsCam')?.value || 'cam1';
    const raw = ($('inpIntrinsicsJson')?.value || '').trim().replace(/^JSON:\s*/i, '');
    if (!raw) return this.resetIntrinsicsFromUI();
    try {
      const obj = JSON.parse(raw);
      if (!obj || typeof obj !== 'object') throw new Error('Expected JSON object');
      const clean = {};
      for (const k of ['w', 'h', 'fovRatio', 'f', 'cx', 'cy', 'cxRatio', 'cyRatio', 'k1', 'k2']) {
        if (obj[k] !== undefined && Number.isFinite(Number(obj[k]))) clean[k] = Number(obj[k]);
      }
      if (!(clean.fovRatio > 0.2 && clean.fovRatio < 4) && !(clean.f > 50 && clean.f < 10000)) {
        throw new Error('Missing valid fovRatio or f');
      }
      const map = this.loadCamIntrinsicsMap();
      map[slot] = clean;
      const label = this.getCamLabelForSlot(slot);
      if (label) map[`label:${label}`] = clean;
      localStorage.setItem(INTRINSICS_STORAGE_KEY, JSON.stringify(map));
      this.refreshIntrinsicsUI();
      this.showToast(`Saved ${slot.toUpperCase()} lens profile${label ? ` (${label})` : ''}`);
    } catch (err) {
      this.showToast(`Invalid intrinsics JSON: ${err.message}`);
    }
  }

  resetIntrinsicsFromUI() {
    const slot = $('selIntrinsicsCam')?.value || 'cam1';
    const map = this.loadCamIntrinsicsMap();
    delete map[slot];
    const label = this.getCamLabelForSlot(slot);
    if (label) delete map[`label:${label}`];
    try { localStorage.setItem(INTRINSICS_STORAGE_KEY, JSON.stringify(map)); } catch { /* ignore */ }
    this.refreshIntrinsicsUI();
    this.showToast(`Reset ${slot.toUpperCase()} lens profile to default`);
  }

  // ─── Dedicated Cam-2 Tracking Worker (A6 — M1 Main-Thread Offload) ──────

  serializeTrackerForWorker(t) {
    if (!t || !t.active) return { active: false };
    return {
      active: true,
      hdW: t.hdW,
      hdH: t.hdH,
      x: t.x,
      y: t.y,
      th: t.th,
      vx: t.vx,
      vy: t.vy,
      vth: t.vth,
      sv: t.sv,
      halfW: t.halfW,
      marks: t.marks,
      useEnd: t.useEnd,
      endOk: t.endOk,
      trusted: t.trusted,
      blind: t.blind,
      okRun: t.okRun,
      farHit: t.farHit,
      endMed: t.endMed,
      lastEnd: t.lastEnd,
      endCosts: Array.isArray(t.endCosts) ? t.endCosts.slice() : [],
      end: t.end ? { ...t.end, T: t.end.T ? Array.from(t.end.T) : null } : null,
      tpl: t.tpl ? Array.from(t.tpl) : null,
      anchor: t.anchor ? Array.from(t.anchor) : null,
      anchorStd: t.anchorStd,
      bank: Array.isArray(t.bank) ? t.bank.map((b) => Array.from(b)) : [],
      lost: t.lost,
      lostFrames: t.lostFrames,
      lastScore: t.lastScore,
      otherSpot: Boolean(t.otherSpot),
    };
  }

  clearCam2Prior() {
    this.cam2Worker?.postMessage({ type: 'prior', epipolarPrior: null, stereoMissMm: null, priorMs: 0 });
  }

  syncStereoTrackerToWorker() {
    if (!this.cam2Worker || !this.cam2UseWorker) return;
    this.cam2Worker.postMessage({ type: 'syncState', state: this.serializeTrackerForWorker(this.stereoTracker) });
  }

  startCam2Worker(stream2, token) {
    this.stopCam2Worker();
    if (
      typeof Worker !== 'function' ||
      typeof MediaStreamTrackProcessor !== 'function' ||
      typeof OffscreenCanvas !== 'function'
    ) {
      return false;
    }
    const baseTrack = stream2?.getVideoTracks?.()[0];
    if (!baseTrack || baseTrack.readyState !== 'live') return false;
    try {
      const cloned = baseTrack.clone();
      const processor = new MediaStreamTrackProcessor({ track: cloned, maxBufferSize: 1 });
      const worker = new Worker('./js/cam2-tracker-worker.js', { type: 'module' });
      this.cam2Worker = worker;
      this.cam2WorkerTrack = cloned;
      this.cam2UseWorker = true;

      worker.onmessage = (e) => {
        const msg = e.data;
        if (!msg || !this.stereoRunning || token !== this.stereoLoopToken) return;
        if (msg.type === 'frame') {
          if (msg.snap && this.stereoTracker) {
            const sn = msg.snap;
            this.stereoTracker.x = sn.x;
            this.stereoTracker.y = sn.y;
            this.stereoTracker.th = sn.th;
            this.stereoTracker.sv = sn.sv;
            if (sn.halfW) this.stereoTracker.halfW = sn.halfW;
            if (typeof sn.endOk === 'boolean') this.stereoTracker.endOk = sn.endOk;
            if (Number.isFinite(sn.shaftUx)) this.stereoTracker.shaftUx = sn.shaftUx;
            if (Number.isFinite(sn.shaftUy)) this.stereoTracker.shaftUy = sn.shaftUy;
            this.stereoTracker.lost = sn.lost;
            this.stereoTracker.lostFrames = sn.lostFrames;
            this.stereoTracker.lastScore = sn.lastScore;
            if (sn.hdW) this.stereoTracker.hdW = sn.hdW;
            if (sn.hdH) this.stereoTracker.hdH = sn.hdH;
          }
          this.handleStereoTrackResult(msg.track2, msg.sharedMs, msg.presented, msg.procW, msg.procH, msg.hdW, msg.hdH);
        } else if (msg.type === 'error') {
          console.warn('Cam 2 worker error; falling back to main-thread rVFC:', msg.error);
          this.stopCam2Worker();
          if (this.stereoRunning && token === this.stereoLoopToken) this.scheduleStereoFrame(token);
        }
      };

      worker.onerror = (err) => {
        console.warn('Cam 2 worker failed; falling back to main-thread rVFC:', err?.message || err);
        this.stopCam2Worker();
        if (this.stereoRunning && token === this.stereoLoopToken) this.scheduleStereoFrame(token);
      };

      const smoothing = Number($('rngSmoothing')?.value || 50) / 100;
      worker.postMessage(
        {
          type: 'init',
          readable: processor.readable,
          mainTimeOrigin: performance.timeOrigin,
          blindfoldRatio: this.stereoBlindfoldRatio,
          smoothing,
        },
        [processor.readable]
      );
      if (this.stereoTracker.active) this.syncStereoTrackerToWorker();
      return true;
    } catch (err) {
      console.warn('Cam 2 worker unavailable; using main-thread rVFC:', err?.message || err);
      this.stopCam2Worker();
      return false;
    }
  }

  stopCam2Worker() {
    this.cam2UseWorker = false;
    if (this.cam2Worker) {
      try { this.cam2Worker.postMessage({ type: 'stop' }); } catch { /* ignore */ }
      try { this.cam2Worker.terminate(); } catch { /* ignore */ }
      this.cam2Worker = null;
    }
    if (this.cam2WorkerTrack) {
      try { this.cam2WorkerTrack.stop(); } catch { /* ignore */ }
      this.cam2WorkerTrack = null;
    }
  }

  // ─── 1-Frame Static-Background Bump Detector & 3-DOF Recovery (B3) ──────

  captureLowResLuma(videoEl, w = 320, h = 180) {
    if (!videoEl || videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) return null;
    if (!this.bgCanvas) {
      this.bgCanvas = document.createElement('canvas');
      this.bgCanvas.width = w;
      this.bgCanvas.height = h;
      this.bgCtx = this.bgCanvas.getContext('2d', { willReadFrequently: true });
    }
    this.bgCtx.drawImage(videoEl, 0, 0, w, h);
    const { data } = this.bgCtx.getImageData(0, 0, w, h);
    const gray = new Uint8Array(w * h);
    for (let i = 0; i < gray.length; i++) {
      gray[i] = (77 * data[i * 4] + 150 * data[i * 4 + 1] + 29 * data[i * 4 + 2]) >> 8;
    }
    return gray;
  }

  captureStereoBgRefs() {
    try {
      const trackerExcludeRect = (tr, w, h) => {
        if (!tr?.active || tr.lost || !(tr.hdW > 0) || !(tr.hdH > 0)) return null;
        const sRes = Math.max(0.5, Math.min(2.5, tr.hdW / 1280));
        const ux = Math.sin(tr.th || 0);
        const uy = Math.cos(tr.th || 0);
        const barrelLen = 170 * sRes;
        const padX = (tr.halfW || 12 * sRes) + 48 * sRes;
        const padTop = 28 * sRes;
        const padBot = 48 * sRes;
        const sx = w / tr.hdW;
        const sy = h / tr.hdH;
        return {
          x0: (Math.min(tr.x, tr.x + ux * barrelLen) - padX) * sx,
          y0: (Math.min(tr.y, tr.y + uy * barrelLen) - padTop) * sy,
          x1: (Math.max(tr.x, tr.x + ux * barrelLen) + padX) * sx,
          y1: (Math.max(tr.y, tr.y + uy * barrelLen) + padBot) * sy,
        };
      };
      const g1 = this.captureLowResLuma(this.video, 320, 180);
      const g2 = this.captureLowResLuma(this.stereoVideo, 320, 180);
      this.bgRefCam1 = g1
        ? captureBackgroundPatches(g1, 320, 180, {
            horizonY: this.vision.config.blindfoldRatio,
            excludeRect: trackerExcludeRect(this.directHd, 320, 180),
          })
        : null;
      this.bgRefCam2 = g2
        ? captureBackgroundPatches(g2, 320, 180, {
            horizonY: this.stereoBlindfoldRatio,
            excludeRect: trackerExcludeRect(this.stereoTracker, 320, 180),
          })
        : null;
    } catch {
      this.bgRefCam1 = null;
      this.bgRefCam2 = null;
    }
  }

  tryStaticBgBumpRecovery(currentMissMm) {
    if (!this.stereoCalibModel || this.stereoCalib.active) return false;
    const now = performance.now();
    if (now - this.lastBumpCheckMs < 1800) return false;
    this.lastBumpCheckMs = now;

    const w1 = this.video?.videoWidth || this.stereoCalibModel.cam1?.w || 1280;
    const h1 = this.video?.videoHeight || this.stereoCalibModel.cam1?.h || 720;
    const w2 = this.stereoVideo?.videoWidth || this.stereoCalibModel.cam2?.w || 1280;
    const h2 = this.stereoVideo?.videoHeight || this.stereoCalibModel.cam2?.h || 720;

    const g1 = this.bgRefCam1?.patches?.length ? this.captureLowResLuma(this.video, 320, 180) : null;
    const g2 = this.bgRefCam2?.patches?.length ? this.captureLowResLuma(this.stereoVideo, 320, 180) : null;
    const m1 = g1 ? matchBackgroundPatches(this.bgRefCam1, g1, 320, 180, { fullW: w1, fullH: h1, cam: this.stereoCalibModel.cam1 }) : null;
    const m2 = g2 ? matchBackgroundPatches(this.bgRefCam2, g2, 320, 180, { fullW: w2, fullH: h2, cam: this.stereoCalibModel.cam2 }) : null;

    const cam1Bumped = Boolean(m1?.ok && m1.medianShiftPx >= 0.8);
    const cam2Bumped = Boolean(m2?.ok && m2.medianShiftPx >= 0.8);

    // Neither camera shows a confirmed background shift (includes plain/bokeh-blurred walls where
    // Shi-Tomasi corners are sparse): test self-verifying 1D clock-jump recovery over [-90, +90] ms!
    if (!cam1Bumped && !cam2Bumped) {
      const curDriftMs = this.stereoReconstructor.getClockDriftMs();
      const driftRes = recoverClockDrift1D(
        this.stereoCalibModel,
        this.stereoReconstructor.buf1,
        this.stereoReconstructor.buf2,
        currentMissMm,
        curDriftMs
      );
      if (driftRes.ok) {
        this.stereoReconstructor.setClockDriftMs(driftRes.dt0DriftMs);
        this.missWatch = null;
        if (this.take) this.take.bumpRecovered = true;
        $('stereoSlipBanner')?.classList.add('hidden');
        $('stereoBumpBanner')?.classList.add('hidden');
        if (this.kinematics.recording) this.setStatus('Recording 3D', 'recording');
        this.showToast(
          `Auto-recovered camera clock jump (${driftRes.dt0DriftMs >= 0 ? '+' : ''}${driftRes.dt0DriftMs.toFixed(1)} ms, miss → ${driftRes.medianMissMm.toFixed(2)} mm)`,
          6000
        );
        return true;
      }
      if (m1?.ok && m2?.ok && m1.medianShiftPx < 0.5 && m2.medianShiftPx < 0.5) {
        if (!this.kinematics.recording) {
          this.showToast('3D calibration is still intact — tracker slid on the pen. Just re-click the pen top!', 7000);
        }
        return false;
      }
    }
    if (!this.bgRefCam1?.patches?.length && !this.bgRefCam2?.patches?.length) return false;

    // Attempt 3-DOF pure-rotation recovery if exactly one camera shifted > 1.5 px (e.g. lid or phone stand tilt)
    const candidates = [];
    if (m2?.ok && m2.medianShiftPx > 1.5 && (!m1?.ok || m1.medianShiftPx < 1.0)) {
      candidates.push({ camIndex: 2, match: m2, cam: this.stereoCalibModel.cam2, label: 'Cam 2 (iPhone)' });
    }
    if (m1?.ok && m1.medianShiftPx > 1.5 && (!m2?.ok || m2.medianShiftPx < 1.0)) {
      candidates.push({ camIndex: 1, match: m1, cam: this.stereoCalibModel.cam1, label: 'Cam 1 (lid)' });
    }

    const curDriftMs = this.stereoReconstructor.getClockDriftMs();
    for (const c of candidates) {
      const rot = solveRotationFromMatches(c.cam, c.match.pairs);
      if (!rot || rot.angleDeg < 0.1 || rot.angleDeg > 12) continue;
      const candCalib = applyCameraBumpRotation(this.stereoCalibModel, c.camIndex, rot.dR);
      const probe = new StereoReconstructor(candCalib);
      probe.dt0DriftMs = curDriftMs;
      const chk = probe.verifyLiveCalibration(this.stereoReconstructor.buf1, this.stereoReconstructor.buf2);
      if (chk.pairs >= 8 && chk.medianMissMm < 1.2 && chk.medianMissMm < currentMissMm * 0.65) {
        this.stereoCalibModel = candCalib;
        this.lastStereoCalibModel = candCalib;
        this.stereoReconstructor.updateCalibrationPose(candCalib);
        this.captureStereoBgRefs();
        this.missWatch = null;
        if (this.take) this.take.bumpRecovered = true;
        $('stereoSlipBanner')?.classList.add('hidden');
        $('stereoBumpBanner')?.classList.add('hidden');
        if (this.kinematics.recording) this.setStatus('Recording 3D', 'recording');
        this.showToast(`Auto-recovered ${c.label} ${rot.angleDeg.toFixed(1)}° bump (miss → ${chk.medianMissMm.toFixed(2)} mm)`, 6000);
        return true;
      }
    }
    return false;
  }

  markStereoCalibStale(reason) {
    if (!this.stereoCalibModel) return;
    this.stereoCalibStale = reason;
    const badge = $('stereoCalibBadge');
    if (badge) {
      badge.textContent = '3D stale: calibrate again';
      badge.className = 'meta-badge stereo-badge warn';
    }
    this.updateReadyLine(performance.now());
  }

  stopStereoCamera() {
    const hadActiveTake = Boolean(this.take);
    if (this.kinematics.recording) this.toggleRecording();
    if (this.stereoCalib.capturing) this.cancelStereoCalibWizard();
    const stopTakePromise = hadActiveTake ? this._lastEndTakePromise : null;
    const hadStream = Boolean(this.stereoStream);
    this.stereoStartToken++;
    this.stereoLoopToken++;
    this.stereoRunning = false;
    this.stopCam2Worker();
    this.bgRefCam1 = null;
    this.bgRefCam2 = null;
    clearInterval(this.readyTimer);
    this.stereoTracker.unlock();
    this.stereoReconstructor.resetState();
    this.stereoFpsTimestamps = [];
    this.stereoMeasuredFps = 0;
    this.stereoFrames = [];
    this.stereoDropPct = 0;
    this.stereoCameraFps = 0;
    this.stereoLastTrack = null;
    this.lastStereoCam1Sample = null;
    this.lastStereoCam2Sample = null;
    this.lastStereoMissMm = null;
    this.cam2LockInfo = null;
    if (this.stereoStream) {
      const oldStream = this.stereoStream;
      this.stereoStream = null;
      const stopTracks = () => oldStream.getTracks().forEach((t) => t.stop());
      if (stopTakePromise) {
        Promise.race([stopTakePromise, new Promise((r) => setTimeout(r, 250))]).finally(stopTracks);
      } else {
        stopTracks();
      }
    }
    if (this.stereoVideo) this.stereoVideo.srcObject = null;
    this.stereoEmptyOverlay?.classList.remove('hidden');
    $('btnStopStereoCam')?.classList.add('hidden');
    $('btnUnlockStereo')?.classList.add('hidden');
    $('stereoBumpBanner')?.classList.add('hidden');
    $('stereoSlipBanner')?.classList.add('hidden');
    this.missWatch = null;
    if ($('telStereoLock')) $('telStereoLock').textContent = 'STANDBY';
    if ($('telStereoFps')) $('telStereoFps').textContent = '—';
    if ($('telStereoMiss')) $('telStereoMiss').textContent = '—';
    if ($('telStereoZ')) $('telStereoZ').textContent = '—';
    if (hadStream) this.markStereoCalibStale('the iPhone camera was restarted since the calibration'); // touching the phone moves it
    else this.updateReadyLine(performance.now());
  }

  sampleStereoHdPatch({ normX, normY, normW, normH, blindfoldRatio, maxW, maxH }) {
    const vid = this.stereoVideo;
    const hdW = vid?.videoWidth;
    const hdH = vid?.videoHeight;
    if (!hdW || !hdH || vid.readyState < 2) return null;
    const blindfoldHdY = Math.floor(blindfoldRatio * hdH);
    const srcX = Math.max(0, Math.floor(normX * hdW));
    const srcY = Math.max(0, Math.floor(normY * hdH));
    const srcX1 = Math.min(hdW, Math.ceil((normX + normW) * hdW));
    const srcY1 = Math.min(blindfoldHdY, Math.ceil((normY + normH) * hdH));
    const srcW = srcX1 - srcX;
    const srcH = srcY1 - srcY;
    if (srcW < 16 || srcH < 20) return null;
    const scale = Math.min(1, maxW / srcW, maxH / srcH);
    const pw = Math.max(16, Math.round(srcW * scale));
    const ph = Math.max(20, Math.round(srcH * scale));
    if (pw > this.stereoHdCanvas.width) this.stereoHdCanvas.width = pw;
    if (ph > this.stereoHdCanvas.height) this.stereoHdCanvas.height = ph;
    this.stereoHdCtx.drawImage(vid, srcX, srcY, srcW, srcH, 0, 0, pw, ph);
    return {
      imageData: this.stereoHdCtx.getImageData(0, 0, pw, ph),
      srcX,
      srcY,
      srcW,
      srcH,
      hdW,
      hdH,
    };
  }

  scheduleStereoFrame(token) {
    if (!this.stereoRunning || token !== this.stereoLoopToken) return;
    const vid = this.stereoVideo;
    if (vid && typeof vid.requestVideoFrameCallback === 'function' && !vid.paused) {
      vid.requestVideoFrameCallback((now, metadata) => {
        if (!this.stereoRunning || token !== this.stereoLoopToken) return;
        const sharedMs =
          typeof metadata?.captureTime === 'number' && metadata.captureTime > 0
            ? metadata.captureTime
            : typeof metadata?.presentationTime === 'number' && metadata.presentationTime > 0
              ? metadata.presentationTime
              : now;
        this.processStereoTick(sharedMs, token, metadata?.presentedFrames);
      });
    } else {
      requestAnimationFrame((ts) => {
        if (!this.stereoRunning || token !== this.stereoLoopToken) return;
        this.processStereoTick(ts, token);
      });
    }
  }

  handleStereoCam1Track(track, sharedMs) {
    if (!track || !track.directHdLock) {
      this.clearCam2Prior();
      return;
    }
    const hdW = track.hdSize?.w || this.video.videoWidth || 1280;
    const s1 = track.detected
      ? {
          t: sharedMs,
          x: track.isoRawTip.x * hdW,
          y: track.isoRawTip.y * hdW,
          ux: track.rawShaftDown.x,
          uy: track.rawShaftDown.y,
          valid: true,
          confidence: track.confidence,
          angleValid: track.angleValid !== false,
        }
      : { t: sharedMs, x: 0, y: 0, ux: 0, uy: 1, valid: false, confidence: 0 };

    this.lastStereoCam1Sample = s1;
    this.stereoReconstructor.pushCam1(s1);
    if (this.cam2Worker && this.cam2UseWorker && this.stereoCalibModel && !this.stereoCalib.active && this.stereoTracker.active) {
      const epipolarPrior = s1.valid
        ? this.stereoReconstructor.getEpipolarPrior(2, s1, this.stereoBlindfoldRatio, { needProbes: this.stereoTracker.lostFrames > 0 })
        : null;
      this.cam2Worker.postMessage({ type: 'prior', epipolarPrior, stereoMissMm: this.lastStereoMissMm, priorMs: sharedMs });
    }
    if (this.stereoCalib.capturing) {
      const keys = ['wave1', 'pivot1', 'horiz1', 'vert1'];
      this.stereoCalib[keys[this.stereoCalib.step]].push(s1);
    }
    if (this.kinematics.recording && this.stereoCalibModel) {
      this.stereoSegCam1.push(s1);
    }
  }

  handleStereoTrackResult(track2, sharedMs, presented, procW, procH, hdW, hdH) {
    this.stereoLastTrack = track2;
    if (this.take) this.noteTakeFrame('cam2', sharedMs, track2, presented);

    if (this.stereoTracker.active) {
      const s2 = track2.detected
        ? {
            t: sharedMs,
            x: track2.isoRawTip.x * (track2.hdSize?.w || hdW),
            y: track2.isoRawTip.y * (track2.hdSize?.w || hdW),
            ux: track2.rawShaftDown.x,
            uy: track2.rawShaftDown.y,
            valid: true,
            confidence: track2.confidence,
            angleValid: track2.angleValid !== false,
          }
        : { t: sharedMs, x: 0, y: 0, ux: 0, uy: 1, valid: false, confidence: 0 };

      this.lastStereoCam2Sample = s2;
      this.stereoReconstructor.pushCam2(s2);
      if (this.stereoCalib.capturing) {
        const keys = ['wave2', 'pivot2', 'horiz2', 'vert2'];
        this.stereoCalib[keys[this.stereoCalib.step]].push(s2);
      }
      if (this.kinematics.recording && this.stereoCalibModel) {
        this.stereoSegCam2.push(s2);
      }

      if (this.stereoCalibModel && !this.stereoCalib.active) {
        const s3d = this.stereoReconstructor.reconstructLatest();
        if (s3d) {
          this.lastStereoMissMm = s3d.valid && Number.isFinite(s3d.missMm) ? s3d.missMm : null;
          this.kinematics.ingestStereoSample(s3d);
          this.watchTracking(s3d);
          if (this.kinematics.recording) {
            this.updateActionButtons();
            const nowP = performance.now();
            if (nowP - this.lastPassageRenderMs >= 66) {
              this.lastPassageRenderMs = nowP;
              this.renderPassageCanvas();
            }
          }
          this.updateStereoTelemetry(track2, s3d);
        }
      }
    }

    const nowUi = performance.now();
    const throttleHud = this.stereoEnabled && this.kinematics.recording;
    if (!throttleHud || nowUi - this.lastStereoDrawMs >= 66) {
      this.lastStereoDrawMs = nowUi;
      this.drawStereoLens(track2, procW, procH);
    }

    this.stereoFpsTimestamps.push(nowUi);
    const cutoff = nowUi - 1000;
    while (this.stereoFpsTimestamps.length > 0 && this.stereoFpsTimestamps[0] < cutoff) {
      this.stereoFpsTimestamps.shift();
    }
    this.stereoMeasuredFps = this.stereoFpsTimestamps.length;
    if (Number.isFinite(presented)) {
      this.stereoFrames.push([nowUi, presented]);
      while (this.stereoFrames[0][0] < nowUi - 2000) this.stereoFrames.shift();
      const [t0, n0] = this.stereoFrames[0], sent = presented - n0;
      if (sent >= 12) {
        this.stereoDropPct = Math.max(0, 100 * (1 - (this.stereoFrames.length - 1) / sent));
        this.stereoCameraFps = (1000 * sent) / Math.max(1, nowUi - t0);
      }
    }

    if (nowUi - this.stereoLastTelMs >= 120) {
      this.stereoLastTelMs = nowUi;
      if (!this.stereoCalibModel || this.stereoCalib.active) this.updateStereoTelemetry(track2, null);
      if (this.stereoCalib.capturing) {
        const k1 = ['wave1', 'pivot1', 'horiz1', 'vert1'][this.stereoCalib.step];
        const k2 = ['wave2', 'pivot2', 'horiz2', 'vert2'][this.stereoCalib.step];
        const c1 = this.stereoCalib[k1].filter((s) => s.valid).length;
        const c2 = this.stereoCalib[k2].filter((s) => s.valid).length;
        if ($('stereoCalibCount')) $('stereoCalibCount').textContent = this.stereoCalib.step === 0 ? this.waveProgress().text : `Cam1 ${c1} · Cam2 ${c2} pts`;
      }
    }
  }

  processStereoTick(sharedMs, token, presented = null) {
    try {
      const vid = this.stereoVideo;
      if (vid && vid.readyState >= 2) {
        const hdW = vid.videoWidth || 1280;
        const hdH = vid.videoHeight || 720;
        const procW = 384;
        const procH = Math.max(120, Math.round((384 / (hdW / hdH)) / 2) * 2);

        let cam2Opts = undefined;
        if (this.stereoCalibModel && !this.stereoCalib.active && this.stereoTracker.active) {
          const peer1 = this.lastStereoCam1Sample;
          const epipolarPrior =
            peer1?.valid && Math.abs(sharedMs - peer1.t) < 150
              ? this.stereoReconstructor.getEpipolarPrior(2, peer1, this.stereoBlindfoldRatio, { needProbes: this.stereoTracker.lostFrames > 0 })
              : null;
          cam2Opts = { epipolarPrior, stereoMissMm: this.lastStereoMissMm };
        }
        const track2 = this.stereoTracker.active
          ? this.stereoTracker.trackFrame(sharedMs, this.stereoBlindfoldRatio, (req) => this.sampleStereoHdPatch(req), procW, procH, cam2Opts)
          : { detected: false, targetLocked: false, confidence: 0, paperPixelsInspected: 0 };
        this.handleStereoTrackResult(track2, sharedMs, presented, procW, procH, hdW, hdH);
      }
    } catch (err) {
      console.error('PenTop stereo frame error:', err);
    } finally {
      this.scheduleStereoFrame(token);
    }
  }

  /**
   * Is the tracking still where it was when the 3D was calibrated? A camera that moved, or a tracker that slid 8 px along the pen,
   * makes the two cameras' sight lines miss each other by more than 3 mm; in good sessions the median stays near 0.4 mm.
   */
  watchTracking(s3d) {
    const w = (this.missWatch ??= { ms: [], bad: false, lastSortMs: 0 });
    if (s3d.valid && !s3d.fallback && Number.isFinite(s3d.missMm)) w.ms.push([s3d.t, s3d.missMm]);
    while (w.ms.length && s3d.t - w.ms[0][0] > 1000) w.ms.shift();
    if (w.ms.length < 20) return;
    const now = performance.now();
    if (now - w.lastSortMs < 150) return;
    w.lastSortMs = now;
    const med = w.ms.map((m) => m[1]).sort((a, b) => a - b)[w.ms.length >> 1];
    if (med > 2.0 && this.tryStaticBgBumpRecovery(med)) {
      return;
    }
    const bad = w.bad ? med > 2 : med > 2.5;
    if (this.take && this.kinematics.recording) {
      this.take.missMm = Math.max(this.take.missMm ?? 0, med);
      if (bad) this.take.offTrack = true;
    }
    if (bad === w.bad) return;
    w.bad = bad;
    $('stereoSlipBanner')?.classList.toggle('hidden', !bad);
    if (this.kinematics.recording) this.setStatus(bad ? 'STOP: tracking is off' : 'Recording 3D', 'recording');
  }

  updateStereoTelemetry(track2, s3d) {
    const elMiss = $('telStereoMiss');
    const elZ = $('telStereoZ');
    const elLock = $('telStereoLock');
    const elFps = $('telStereoFps');
    if (elFps) {
      if (this.stereoMeasuredFps >= 5) {
        const drop = Math.round(this.stereoDropPct || 0);
        elFps.textContent = drop >= 5 ? `${this.stereoMeasuredFps} fps · ${drop}% drop` : `${this.stereoMeasuredFps} fps`;
        elFps.className =
          this.stereoMeasuredFps < 24 || drop >= 15
            ? 'tel-val warn'
            : this.stereoMeasuredFps < 40 || drop >= 5
              ? 'tel-val active'
              : 'tel-val ok';
      } else {
        elFps.textContent = '—';
        elFps.className = 'tel-val';
      }
    }
    if (elLock) {
      if (track2?.detected) {
        elLock.textContent = `${track2.confidence}%`;
        elLock.className = track2.confidence >= 80 ? 'tel-val ok' : 'tel-val active';
      } else {
        elLock.textContent = track2?.targetLocked ? 'LOST' : 'UNLOCKED';
        elLock.className = track2?.targetLocked ? 'tel-val warn' : 'tel-val';
      }
    }
    if (s3d && elMiss && elZ) {
      elMiss.textContent = `${s3d.missMm.toFixed(2)} mm`;
      elMiss.className = s3d.missMm <= 2.0 ? 'tel-val ok' : s3d.missMm <= 3.5 ? 'tel-val active' : 'tel-val warn';
      elZ.textContent = s3d.zValid ? `${s3d.zMm.toFixed(1)} mm` : '1-CAM';
      elZ.className = s3d.zValid ? (s3d.penDown ? 'tel-val ok' : 'tel-val active') : 'tel-val warn';
      $('stereoBumpBanner')?.classList.toggle('hidden', !s3d.bumpWarning || Boolean(this.missWatch?.bad)); // one banner at a time
    }
    this.updateFilmingHudTelemetry(s3d);
  }

  drawStereoLens(track2, procW, procH) {
    if (!this.stereoCtx) return;
    if (!this.stereoLogicalW || !this.stereoLogicalH) this.resizeStereoCanvas();
    const ctx = this.stereoCtx;
    const cw = this.stereoLogicalW || 360;
    const ch = this.stereoLogicalH || 240;
    const dpr = this.stereoDpr || 1;
    const theme = this.getCanvasTheme();

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const horizonPx = Math.round(this.stereoBlindfoldRatio * ch);

    // Strictly clip live Cam 2 video ABOVE its blindfold horizon (0 paper pixels inspected!)
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, cw, horizonPx);
    ctx.clip();
    if (this.stereoVideo && this.stereoVideo.readyState >= 2) {
      ctx.drawImage(this.stereoVideo, 0, 0, cw, ch);
    }
    ctx.restore();

    // Opaque Optical Exclusion Zone below Cam 2 horizon
    ctx.fillStyle = theme.blindfold;
    ctx.fillRect(0, horizonPx, cw, ch - horizonPx);
    const hatch = this.getExclusionHatchPattern(ctx);
    if (hatch) {
      ctx.fillStyle = hatch;
      ctx.fillRect(0, horizonPx, cw, ch - horizonPx);
    }

    // Draggable exclusion horizon line + grab handle
    ctx.strokeStyle = theme.horizon;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, horizonPx);
    ctx.lineTo(cw, horizonPx);
    ctx.stroke();

    const hw = 44;
    ctx.fillStyle = theme.horizon;
    ctx.fillRect(cw / 2 - hw / 2, horizonPx - 2.5, hw, 5);

    // Cam 2 Tactical Tag & Exclusion Label
    ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = 'rgba(12, 16, 22, 0.78)';
    ctx.fillRect(8, 8, 94, 17);
    ctx.fillStyle = theme.ray;
    ctx.fillText('CAM 2 · 3D', 14, 20);

    if (ch - horizonPx >= 24) {
      ctx.textAlign = 'center';
      ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
      ctx.fillText('0 PAPER PX · CAM 2', cw / 2, horizonPx + Math.min(24, (ch - horizonPx) * 0.55));
      ctx.textAlign = 'left';
    }

    // Cam 2 Target Lock Reticle + Barrel Axis
    if (track2?.detected && track2.tip) {
      const sx = cw / procW;
      const sy = ch / procH;
      const tx = track2.tip.x * sx;
      const ty = track2.tip.y * sy;
      const ux = track2.shaftDown.x;
      const uy = track2.shaftDown.y;

      ctx.strokeStyle = theme.ray;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(tx + ux * 64, Math.min(ch - 6, ty + uy * 64));
      ctx.stroke();
      ctx.setLineDash([]);

      const br = 11, arm = 4;
      ctx.strokeStyle = theme.horizon;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(tx - br, ty - br + arm); ctx.lineTo(tx - br, ty - br); ctx.lineTo(tx - br + arm, ty - br);
      ctx.moveTo(tx + br - arm, ty - br); ctx.lineTo(tx + br, ty - br); ctx.lineTo(tx + br, ty - br + arm);
      ctx.moveTo(tx + br, ty + br - arm); ctx.lineTo(tx + br, ty + br); ctx.lineTo(tx + br - arm, ty + br);
      ctx.moveTo(tx - br + arm, ty + br); ctx.lineTo(tx - br, ty + br); ctx.lineTo(tx - br, ty + br - arm);
      ctx.stroke();

      const degStr = Number.isFinite(track2.angleDeg) ? ` θ${track2.angleDeg >= 0 ? '+' : ''}${track2.angleDeg.toFixed(0)}°` : '';
      const tag = `LCK ${track2.confidence}%${degStr}`;
      const tw = ctx.measureText(tag).width + 10;
      const lx = tx + br + 8 + tw < cw - 6 ? tx + br + 8 : Math.max(6, tx - br - 8 - tw);
      const ly = Math.max(20, Math.min(horizonPx - 8, ty - 4));
      ctx.fillStyle = 'rgba(12, 16, 22, 0.84)';
      ctx.fillRect(lx, ly - 11, tw, 15);
      ctx.strokeStyle = 'rgba(120, 210, 230, 0.45)';
      ctx.lineWidth = 1;
      ctx.strokeRect(lx, ly - 11, tw, 15);
      ctx.fillStyle = theme.ray;
      ctx.fillText(tag, lx + 5, ly);
    }
    if (this.stereoRunning) this.drawLockZoom(ctx, cw, horizonPx, this.stereoVideo, this.stereoTracker, this.stereoBlindfoldRatio, track2?.tip ? (track2.tip.x * cw) / procW : 0, track2?.tip ? (track2.tip.y * ch) / procH : 1e9);
  }

  startStereoCalibWizard() {
    if (!this.running || !this.stereoRunning) {
      return this.showToast('Start BOTH Webcam (Cam 1) and iPhone Cam 2 first.');
    }
    if (this.kinematics.recording) return this.showToast('Stop recording before you calibrate.');
    if (this.stereoCalib.capturing) this.keepCalibStep('restarted');
    if (!this.directHd.active || !this.stereoTracker.active) {
      return this.showToast('Click your pen cap on BOTH camera feeds to lock tracking first.');
    }
    if (!this.stereoCalib.active) {
      this.stereoCalibBackup = [this.directHd, this.stereoTracker].map((t) => ({
        tracker: t,
        spot: t.spot || null,
        otherSpot: Boolean(t.otherSpot),
        anchor: t.anchor,
      }));
    }
    this.lastStereoMissMm = null;
    this.clearCam2Prior();
    // Re-anchor Cam-2 Worker clock epoch so any mid-session USB/Continuity Camera PTS jump
    // (> 120 ms) is cleanly zeroed before the 10 s 3D wave calibration sweep!
    this.cam2Worker?.postMessage({ type: 'reanchorClock' });
    const focused = document.activeElement;
    if (focused && ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(focused.tagName)) {
      focused.blur();
    }
    const w1 = this.video.videoWidth || 1280, h1 = this.video.videoHeight || 720;
    const w2 = this.stereoVideo.videoWidth || 1280, h2 = this.stereoVideo.videoHeight || 720;
    const penMm = Math.max(90, Math.min(200, Number($('inpStereoPenMm')?.value) || 140));
    const cam1Intr = makeIntrinsics(w1, h1, 0.785, this.getSavedCamIntrinsics('cam1'));
    const cam2Intr = makeIntrinsics(w2, h2, 0.701, this.getSavedCamIntrinsics('cam2'));
    this.stereoCalibrator = new StereoCalibrator({
      cam1: cam1Intr,
      cam2: cam2Intr,
      penLengthMm: penMm,
    });
    this.stereoCalib = {
      active: true,
      capturing: false,
      step: 0,
      wave1: [], wave2: [],
      pivot1: [], pivot2: [],
      horiz1: [], horiz2: [],
      vert1: [], vert2: [],
    };
    this.calibPending = {
      id: new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19),
      penLengthMm: penMm,
      cam1: { w: cam1Intr.w, h: cam1Intr.h, f: cam1Intr.f, cx: cam1Intr.cx, cy: cam1Intr.cy, k1: cam1Intr.k1, k2: cam1Intr.k2 },
      cam2: { w: cam2Intr.w, h: cam2Intr.h, f: cam2Intr.f, cx: cam2Intr.cx, cy: cam2Intr.cy, k1: cam2Intr.k1, k2: cam2Intr.k2 },
      steps: [],
    };
    this.calibUploadJobs = [];
    $('stereoCalibBox')?.classList.remove('hidden');
    $('stereoBumpBanner')?.classList.add('hidden');
    this.updateStereoWizardUI();
    if (this.wantsSound()) this.openMic(); // so that the browser asks for the microphone now, not during the first line
  }

  cancelStereoCalibWizard() {
    if (this.stereoCalib.capturing) this.keepCalibStep('cancelled');
    this.stereoCalib.active = false;
    this.stereoCalib.capturing = false;
    this.clearCam2Prior();
    if (this.stereoCalibBackup) {
      for (const b of this.stereoCalibBackup) {
        b.tracker.spot = b.spot;
        // A click made while the box was open may sit at another place of the pen than the calibration that is kept
        b.tracker.otherSpot = b.otherSpot || (Boolean(this.stereoCalibModel) && b.tracker.anchor !== b.anchor);
      }
      this.stereoCalibBackup = null;
      if (this.stereoCalibModel && (this.directHd.otherSpot || this.stereoTracker.otherSpot)) {
        this.showToast('The earlier calibration is kept, but the pen was clicked again: click the pen top once more in both pictures.', 10000);
      }
    }
    $('stereoCalibBox')?.classList.add('hidden');
  }

  resetStereoCalibration() {
    if (this.kinematics.recording) this.toggleRecording();
    this.stereoCalibModel = null;
    this.stereoCalibStale = null;
    this.stereoCalibBackup = null;
    this.clearCam2Prior();
    for (const t of [this.directHd, this.stereoTracker]) { t.spot = null; t.otherSpot = false; }
    this.stereoReconstructor.setCalibration(null);
    $('btnStereoCalibReset')?.classList.add('hidden');
    $('stereoBumpBanner')?.classList.add('hidden');
    $('stereoSlipBanner')?.classList.add('hidden');
    this.missWatch = null;
    const badge = $('stereoCalibBadge');
    if (badge) {
      badge.textContent = 'Uncalibrated';
      badge.className = 'meta-badge stereo-badge';
    }
    this.updateReadyLine(performance.now());
    this.showToast('Stereo 3D calibration cleared');
  }

  /**
   * Steps 2-4: both trackers must still sit where they sat in the wave, or the wave has to be done again.
   * In 30 ray-traced sessions every one up to 5.2 px gave a good line, every one from 7.3 px a bad one.
   */
  checkStillLocked(stream1, stream2) {
    const px = this.stereoCalibrator.checkAgreementPx(stream1, stream2);
    if (px === null || px < 6) return;
    this.stereoCalib.step = 0;
    throw new Error(`the cameras disagree by ${px.toFixed(0)} px since the wave (good is under 5): the tracking slid along the pen, or a camera moved. Click the pen top again in both pictures and start again with the wave.`);
  }

  /** Keep the raw streams and the film of the calibration step that just ended, so that it can be solved again later. */
  keepCalibStep(result, stepNo = this.stereoCalib.step) {
    const take = this.take;
    const rec = this.calibPending;
    if (!take || !rec) return;
    const step = { step: ['wave', 'pivot', 'horiz', 'vert'][stepNo], result, take: null };
    rec.steps.push(step);
    const stem = `calib-${rec.id}-${rec.steps.length}-${step.step}`;
    const job = this.endTake(take)
      .then(() => this.uploadTake(take, stem))
      .then((t) => {
        if (result !== 'ok' && t?.cams) {
          const compactCams = {};
          for (const [cam, c] of Object.entries(t.cams)) {
            compactCams[cam] = { clip: c?.clip || null };
          }
          step.take = {
            ...(t.error ? { error: t.error } : {}),
            cams: compactCams,
          };
        } else {
          step.take = t;
        }
      })
      .catch((err) => {
        step.take = { error: err.message };
        this.showToast(`Calibration video not saved: ${err.message}`, 12000);
      });
    this.calibUploadJobs.push(job);
  }

  updateStereoWizardUI() {
    const STEPS = [
      {
        label: 'Step 1/4 · 3D Pen Wave (10s)',
        prompt: 'Wave the locked pen cap for 10 seconds in a big ~20 cm figure-8 strictly ABOVE both red lines: left/right, up/down AND toward/away from the MacBook. Brisk, but without losing the lock.',
      },
      {
        label: 'Step 2/4 · Nib-Pinned Pivot (2s)',
        prompt: 'Plant your pen tip firmly on ONE stationary spot on the hidden paper and swirl the top in a ~20° circle.',
      },
      {
        label: 'Step 3/4 · Horizontal Stroke (2s)',
        prompt: 'Draw one straight horizontal line Left → Right on your hidden paper.',
      },
      {
        label: 'Step 4/4 · Vertical Stroke (2s)',
        prompt: 'Draw one straight vertical line Top → Bottom on your hidden paper.',
      },
    ];
    const st = STEPS[this.stereoCalib.step] || STEPS[0];
    if ($('stereoCalibStepLabel')) $('stereoCalibStepLabel').textContent = st.label;
    if ($('stereoCalibPrompt')) $('stereoCalibPrompt').textContent = st.prompt;
    if ($('btnStereoStepAction')) {
      $('btnStereoStepAction').textContent = this.stereoCalib.capturing
        ? `Finish Step ${this.stereoCalib.step + 1}`
        : `Start Step ${this.stereoCalib.step + 1}`;
    }
    if (!this.stereoCalib.capturing && $('stereoCalibCount')) {
      $('stereoCalibCount').textContent = 'Ready';
    }
  }

  /** How long the wave is and how much of the space it has covered so far. The iPhone looks from the side, so its left-right is near-far. */
  waveProgress() {
    const { wave1, wave2 } = this.stereoCalib;
    const range = (arr, k) => {
      const v = arr.filter((s) => s.valid).map((s) => s[k]).sort((a, b) => a - b);
      return v.length < 10 ? 0 : v[Math.floor(v.length * 0.97)] - v[Math.floor(v.length * 0.03)];
    };
    const w1 = (this.video?.videoWidth || 1280) / 1280, w2 = (this.stereoVideo?.videoWidth || 1280) / 1280;
    const sec = wave1.length > 1 ? (wave1[wave1.length - 1].t - wave1[0].t) / 1000 : 0;
    const parts = [['left-right', range(wave1, 'x') / w1, 230], ['up-down', range(wave1, 'y') / w1, 130], ['near-far', range(wave2, 'x') / w2, 230]];
    const lost = Math.max(...[wave1, wave2].map((a) => (a.length ? a.filter((s) => !s.valid).length / a.length : 0)));
    const missing = [...(sec < 10 ? [`${Math.ceil(10 - sec)} s more`] : []), ...parts.filter(([, px, need]) => px < need).map(([name]) => `more ${name}`), ...(lost > 0.15 ? ['pen lost too often: slower'] : [])];
    return { ok: missing.length === 0, missing, text: missing.length ? `Keep waving: ${missing.join(', ')}` : 'Enough: press Finish' };
  }

  /** The finished calibration in plain words: null when good, else what is weak about it. */
  calibrationDoubts(m) {
    return [
      (m.azimuthDeg < 35 || m.azimuthDeg > 110) && `the cameras are ${m.azimuthDeg.toFixed(0)}° apart: move the iPhone to 60-75°`,
      m.sigmaZMm > 0.8 && `the two lines are not flat (${m.sigmaZMm.toFixed(1)} mm): keep the tip on the paper`,
    ].filter(Boolean);
  }

  advanceStereoCalibStep() {
    const sc = this.stereoCalib;
    if (!sc.active) return;

    if (!sc.capturing) {
      if (!this.directHd.active || !this.stereoTracker.active) {
        return this.showToast('Click your pen cap on BOTH camera feeds to lock tracking first.');
      }
      if (sc.step === 0) {
        for (const t of [this.directHd, this.stereoTracker]) {
          t.spot = this.snapshotTrackerSpot(t);
          t.otherSpot = false;
        }
      }
      const k1 = ['wave1', 'pivot1', 'horiz1', 'vert1'][sc.step];
      const k2 = ['wave2', 'pivot2', 'horiz2', 'vert2'][sc.step];
      sc[k1] = [];
      sc[k2] = [];
      sc.capturing = true;
      this.beginTake({ video: this.mediaRecorder?.state !== 'recording' });
      this.updateStereoWizardUI();
      return;
    }

    if (sc.step === 0 && !sc.askedForMore) {
      const wave = this.waveProgress();
      if (!wave.ok) {
        sc.askedForMore = true; // a second press finishes anyway
        return this.showToast(`Keep waving: ${wave.missing.join(', ')}. (Press Finish again to stop here.)`, 5000);
      }
    }
    sc.askedForMore = false;
    sc.capturing = false;
    const stepNo = sc.step;
    let result = 'ok';
    try {
      if (sc.step === 0) {
        const ext = this.stereoCalibrator.solveExtrinsicsFromWave(sc.wave1, sc.wave2);
        this.showToast(`Step 1 OK · ${ext.azimuthDeg.toFixed(0)}° separation · Δt ${ext.dt0Ms.toFixed(0)} ms · ${ext.reprojPx.toFixed(2)} px`);
        sc.step = 1;
        this.updateStereoWizardUI();
      } else if (sc.step === 1) {
        this.checkStillLocked(sc.pivot1, sc.pivot2);
        const penMm = Math.max(90, Math.min(200, Number($('inpStereoPenMm')?.value) || 140));
        const ps = this.stereoCalibrator.solvePenLengthFromPivot(sc.pivot1, sc.pivot2, penMm);
        this.showToast(`Step 2 OK · Pivot RMS ${ps.pivotRmsMm.toFixed(2)} mm · Swirl ${ps.swingStdDeg.toFixed(0)}°`);
        sc.step = 2;
        this.updateStereoWizardUI();
      } else if (sc.step === 2) {
        if (sc.horiz1.filter((s) => s.valid).length < 10 || sc.horiz2.filter((s) => s.valid).length < 10) {
          throw new Error('Too few frames on horizontal stroke — draw slowly Left → Right while locked.');
        }
        this.checkStillLocked(sc.horiz1, sc.horiz2);
        sc.step = 3;
        this.updateStereoWizardUI();
      } else {
        this.checkStillLocked(sc.vert1, sc.vert2);
        const plane = this.stereoCalibrator.solvePaperPlaneFromL(sc.horiz1, sc.horiz2, sc.vert1, sc.vert2);
        const model = this.stereoCalibrator.getCalibrationModel();
        this.stereoCalibModel = model;
        this.lastStereoCalibModel = model;
        this.stereoCalibStale = null;
        this.stereoCalibBackup = null;
        this.calibRecord = this.calibPending;
        this.stereoReconstructor.setCalibration(model);
        this.captureStereoBgRefs();
        this.missWatch = null;
        $('stereoSlipBanner')?.classList.add('hidden');
        sc.active = false;
        $('stereoCalibBox')?.classList.add('hidden');
        $('btnStereoCalibReset')?.classList.remove('hidden');
        $('btnRecord').disabled = false;
        $('btnNewLine').disabled = false;
        const badge = $('stereoCalibBadge');
        if (badge) {
          badge.textContent = `3D Locked · ${model.azimuthDeg.toFixed(0)}° · ±${plane.sigmaZMm.toFixed(2)} mm · Δt ${model.dt0Ms.toFixed(0)} ms`;
          badge.className = 'meta-badge stereo-badge ok';
        }
        const doubts = this.calibrationDoubts(model);
        if (doubts.length > 0 && badge) {
          badge.textContent = '3D weak: calibrate again';
          badge.className = 'meta-badge stereo-badge warn';
        }
        this.showToast(doubts.length > 0 ? `3D calibration is WEAK: ${doubts.join('; ')}. Better calibrate again before you record.` : 'Stereo 3D Locked: calibration is good. Press Record (R) and write flat on your desk.', doubts.length > 0 ? 15000 : 5000);
      }
    } catch (err) {
      result = err.message;
      this.showToast(`Step ${stepNo + 1} failed: ${err.message}`, 12000);
      this.updateStereoWizardUI();
    }
    this.keepCalibStep(result, stepNo);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.penTopApp = new PenTopStudioApp();
});
