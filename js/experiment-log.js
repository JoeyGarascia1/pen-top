/**
 * Science Project Passage Experiment Logger (v3 — Proper Pooled CER & WER)
 *
 * Fixes audit issues:
 *  - Computes true Character Error Rate (CER = charEdits / refCharLen) and
 *    Word Error Rate (WER = wordEdits / refWordLen), strictly dividing by the
 *    reference length (not max(ref, hyp)!)
 *  - Scores Offline Matcher and Gemini 4 Neon SEPARATELY
 *  - Pools total edit counts across trials (instead of unweighted per-trial averages)
 */

const LOG_STORAGE_KEY = 'penTopLab_passageTrials_v3';

function normalizeText(str) {
  return (str || '')
    .toUpperCase()
    .replace(/['’`]/g, '') // Strip apostrophes before splitting so "DON'T" stays 1 word ("DONT")
    .replace(/[^A-Z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function levenshtein(seqA, seqB) {
  const m = seqA.length;
  const n = seqB.length;
  if (m === 0) return n;
  if (n === 0) return m;

  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = seqA[i - 1] === seqB[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  return dp[m][n];
}

export function computeErrorRates(groundTruth, prediction) {
  const gt = normalizeText(groundTruth);
  const pred = normalizeText(prediction);
  if (!gt) return null;

  const gtChars = gt.replace(/\s+/g, '');
  const predChars = pred.replace(/\s+/g, '');
  const charEdits = levenshtein(gtChars, predChars);
  const refChars = Math.max(1, gtChars.length);
  const cer = Math.round((charEdits / refChars) * 100);

  const gtWords = gt.split(' ');
  const predWords = pred ? pred.split(' ') : [];
  const wordEdits = levenshtein(gtWords, predWords);
  const refWords = Math.max(1, gtWords.length);
  const wer = Math.round((wordEdits / refWords) * 100);

  return {
    charEdits,
    refChars,
    cer,
    charAccuracy: Math.max(0, 100 - cer),
    wordEdits,
    refWords,
    wer,
    wordAccuracy: Math.max(0, 100 - wer),
  };
}

export class ExperimentLogger {
  constructor() {
    this.trials = [];
    this.load();
  }

  load() {
    try {
      const raw = localStorage.getItem(LOG_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) this.trials = parsed;
      }
    } catch {
      this.trials = [];
    }
  }

  save() {
    try {
      localStorage.setItem(LOG_STORAGE_KEY, JSON.stringify(this.trials));
    } catch {
      // Ignore storage quota
    }
  }

  addTrial({
    groundTruth,
    localText,
    aiText,
    sourceType,
    visionMode,
    penUpMode,
    leverLengthPx,
    calibrated = false,
    lineCount,
    strokeCount,
  }) {
    const gt = (groundTruth || '').trim();
    // Score whenever that decoder actually ran (non-null/undefined) — an empty string ""
    // prediction is scored honestly as 100% CER / 100% WER rather than dropped!
    const hasLocal = localText !== null && localText !== undefined;
    const hasAi = aiText !== null && aiText !== undefined;
    const offlineMetrics = gt && hasLocal ? computeErrorRates(gt, localText) : null;
    const neonMetrics = gt && hasAi ? computeErrorRates(gt, aiText) : null;

    const trial = {
      id: this.trials.length + 1,
      timestamp: new Date().toISOString(),
      groundTruth: gt || '(unlabeled)',
      localText: hasLocal ? ((localText || '').replace(/\n/g, ' / ') || '(empty)') : '—',
      aiText: hasAi ? ((aiText || '').replace(/\n/g, ' / ') || '(empty)') : '—',
      offlineMetrics,
      neonMetrics,
      sourceType,
      visionMode,
      penUpMode,
      leverLengthPx,
      calibrated,
      lineCount,
      strokeCount,
    };

    this.trials.unshift(trial);
    this.save();
    return trial;
  }

  clearAll() {
    this.trials = [];
    this.save();
  }

  /**
   * Pooled CER & WER across all labeled trials (separately for Offline and Neon!).
   */
  getSummary() {
    const pool = (key) => {
      let cEd = 0, cRef = 0, wEd = 0, wRef = 0;
      for (const t of this.trials) {
        const m = t[key];
        if (!m) continue;
        cEd += m.charEdits;
        cRef += m.refChars;
        wEd += m.wordEdits;
        wRef += m.refWords;
      }
      if (cRef === 0) return null;
      const cer = Math.round((cEd / cRef) * 100);
      const wer = Math.round((wEd / Math.max(1, wRef)) * 100);
      return {
        cer,
        wer,
        charAccuracy: Math.max(0, 100 - cer),
        wordAccuracy: Math.max(0, 100 - wer),
      };
    };

    return {
      totalTrials: this.trials.length,
      offline: pool('offlineMetrics'),
      neon: pool('neonMetrics'),
    };
  }

  exportCsv() {
    const headers = [
      'Trial',
      'Timestamp',
      'Source',
      'VisionMode',
      'PenUpMode',
      'Calibrated',
      'LeverLengthPx',
      'Lines',
      'Strokes',
      'GroundTruth',
      'OfflineTranscript',
      'OfflineCERPct',
      'OfflineWERPct',
      'NeonTranscript',
      'NeonCERPct',
      'NeonWERPct',
    ];
    const esc = (v) => {
      const s = v === null || v === undefined ? '' : String(v);
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const rows = [headers.join(',')];
    for (const t of [...this.trials].reverse()) {
      rows.push(
        [
          t.id,
          t.timestamp,
          t.sourceType,
          t.visionMode,
          t.penUpMode,
          t.calibrated ? 'TRUE' : 'FALSE',
          t.leverLengthPx,
          t.lineCount,
          t.strokeCount,
          t.groundTruth,
          t.localText,
          t.offlineMetrics?.cer ?? '',
          t.offlineMetrics?.wer ?? '',
          t.aiText,
          t.neonMetrics?.cer ?? '',
          t.neonMetrics?.wer ?? '',
        ]
          .map(esc)
          .join(',')
      );
    }
    return rows.join('\n');
  }
}
