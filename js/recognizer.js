/**
 * Hierarchical Multi-Line Passage Decoder
 *
 * 1. Offline Engine:
 *    - Segments each notebook line into Words (via adaptive horizontal gap clustering)
 *      and Characters (via overlapping stroke grouping)
 *    - Runs $P Multistroke Point-Cloud matching on each character (plus user-trained templates)
 *    - Applies a lightweight character-lattice lexicon rescorer to recover clean English words
 *      from slightly noisy pen-top strokes
 *
 * 2. Gemini Vision Passage Reader:
 *    - Sends the full high-resolution ruled multi-line Passage Sheet PNG to Gemini
 *      to transcribe entire sentences and paragraphs using visual + grammatical context
 */

import { GLYPHS } from './simulator.js';

const NUM_POINTS = 32;
const CUSTOM_TEMPLATES_KEY = 'penTopLab_customTemplates_v1';

// Compact everyday + science-project vocabulary for offline word-lattice rescoring
const LEXICON = new Set([
  'A', 'I', 'AM', 'AN', 'AS', 'AT', 'BE', 'BY', 'DO', 'GO', 'HE', 'HI', 'IF', 'IN', 'IS', 'IT',
  'ME', 'MY', 'NO', 'OF', 'ON', 'OR', 'SO', 'TO', 'UP', 'US', 'WE',
  'ALL', 'AND', 'ARE', 'BIG', 'BOX', 'BUT', 'CAN', 'CAT', 'DAY', 'DID', 'DOG', 'END', 'FAR',
  'FOR', 'FUN', 'GET', 'GOT', 'HAD', 'HAS', 'HER', 'HIM', 'HIS', 'HOW', 'INK', 'ITS', 'LAB',
  'LET', 'LOW', 'MAN', 'MAP', 'MAY', 'NEW', 'NOT', 'NOW', 'OFF', 'OLD', 'ONE', 'OUR', 'OUT',
  'OWN', 'PEN', 'PUT', 'RAN', 'RAW', 'RED', 'RUN', 'SAW', 'SAY', 'SEE', 'SET', 'SHE', 'SIX',
  'SKY', 'SUN', 'TEN', 'THE', 'TIP', 'TOO', 'TOP', 'TRY', 'TWO', 'USE', 'WAY', 'WHO', 'WHY',
  'WIN', 'YES', 'YET', 'YOU',
  'ABLE', 'ALSO', 'AREA', 'AUTO', 'AXIS', 'BACK', 'BASE', 'BEEN', 'BEST', 'BLUE', 'BOOK',
  'BOTH', 'CALL', 'CAME', 'CODE', 'COME', 'COPY', 'DARK', 'DATA', 'DESK', 'DONE', 'DOWN',
  'DRAW', 'EACH', 'EDGE', 'EVEN', 'EVER', 'FACE', 'FACT', 'FAIR', 'FAST', 'FEEL', 'FIND',
  'FINE', 'FIVE', 'FLOW', 'FORM', 'FOUR', 'FREE', 'FROM', 'FULL', 'GAIN', 'GAVE', 'GIVE',
  'GOAL', 'GOOD', 'GRAY', 'GRID', 'GRIP', 'GROW', 'HAND', 'HARD', 'HAVE', 'HEAD', 'HEAR',
  'HELP', 'HERE', 'HIDE', 'HIGH', 'HOLD', 'HOME', 'HOPE', 'IDEA', 'INTO', 'JUST', 'KEEP',
  'KEPT', 'KIND', 'KNEW', 'KNOW', 'LAST', 'LATE', 'LEFT', 'LENS', 'LESS', 'LIFT', 'LIKE',
  'LINE', 'LINK', 'LIST', 'LIVE', 'LOCK', 'LONG', 'LOOK', 'LOOP', 'LOST', 'LOVE', 'MADE',
  'MAKE', 'MANY', 'MARK', 'MASK', 'MATH', 'MEAN', 'MIND', 'MODE', 'MORE', 'MOST', 'MOVE',
  'MUCH', 'MUST', 'NAME', 'NEAR', 'NEED', 'NEON', 'NEXT', 'NICE', 'NINE', 'NOTE', 'ONLY',
  'ONTO', 'OPEN', 'OVER', 'PAGE', 'PAIR', 'PART', 'PASS', 'PAST', 'PATH', 'PEAK', 'PLAN',
  'PLAY', 'PLOT', 'PURE', 'PUSH', 'READ', 'REAL', 'REST', 'RISE', 'ROOM', 'RULE', 'SAFE',
  'SAID', 'SAME', 'SAVE', 'SCAN', 'SEEN', 'SELF', 'SEND', 'SENT', 'SHOW', 'SIDE', 'SIGN',
  'SIZE', 'SLOW', 'SOFT', 'SOME', 'SOON', 'SORT', 'SPOT', 'STAR', 'STAY', 'STEP', 'STOP',
  'SUCH', 'SURE', 'TAKE', 'TALK', 'TALL', 'TAPE', 'TASK', 'TEAM', 'TELL', 'TERM', 'TEST',
  'TEXT', 'THAN', 'THAT', 'THEM', 'THEN', 'THEY', 'THIN', 'THIS', 'TILT', 'TIME', 'TINY',
  'TOLD', 'TONE', 'TOOK', 'TOOL', 'TRUE', 'TUNE', 'TURN', 'TYPE', 'UNIT', 'UPON', 'USED',
  'USER', 'VARY', 'VERY', 'VIEW', 'WAIT', 'WALK', 'WALL', 'WANT', 'WARM', 'WAVE', 'WEEK',
  'WELL', 'WENT', 'WERE', 'WHAT', 'WHEN', 'WIDE', 'WILL', 'WITH', 'WORD', 'WORK', 'WRAP',
  'YEAR', 'YOUR', 'ZERO',
  'ABOUT', 'ABOVE', 'AFTER', 'AGAIN', 'ANGLE', 'APPLY', 'BELOW', 'BLIND', 'BOARD', 'BRAIN',
  'BUILD', 'CALM', 'CLEAR', 'CLOSE', 'COLOR', 'COUNT', 'CURVE', 'DAILY', 'DEPTH', 'DRAFT',
  'EARLY', 'EMPTY', 'ENTER', 'ERROR', 'EVERY', 'EXACT', 'FIELD', 'FINAL', 'FIRST', 'FIXED',
  'FOCUS', 'FORCE', 'FOUND', 'FRAME', 'FRONT', 'GLASS', 'GRAPH', 'GREAT', 'GREEN', 'GROUP',
  'GUESS', 'GUIDE', 'HELLO', 'HUMAN', 'IMAGE', 'INDEX', 'INPUT', 'LABEL', 'LARGE', 'LASER',
  'LATER', 'LEARN', 'LEVEL', 'LEVER', 'LIGHT', 'LIMIT', 'LINES', 'LOCAL', 'LOGIC', 'LOWER',
  'MATCH', 'MODEL', 'MOVES', 'NEVER', 'NOISE', 'NOTES', 'OPTIC', 'ORDER', 'OTHER', 'OUTER',
  'PAGES', 'PAPER', 'PAUSE', 'PHASE', 'PHONE', 'PIVOT', 'PIXEL', 'PLACE', 'PLAIN', 'PLANE',
  'POINT', 'POWER', 'PRESS', 'PRINT', 'PROOF', 'QUICK', 'QUIET', 'RANGE', 'RATIO', 'REACH',
  'READS', 'READY', 'RIGHT', 'RIGID', 'ROUND', 'SCALE', 'SCENE', 'SCORE', 'SENSE', 'SHAFT',
  'SHAPE', 'SHEET', 'SHIFT', 'SHORT', 'SHOWN', 'SHOWS', 'SIGHT', 'SINCE', 'SLOPE', 'SMALL',
  'SMART', 'SOLID', 'SOLVE', 'SOUND', 'SPACE', 'SPEED', 'STAGE', 'START', 'STATE', 'STILL',
  'STOPS', 'STORY', 'STUDY', 'STYLE', 'SWEEP', 'TABLE', 'TEACH', 'TESTS', 'THANK', 'THEIR',
  'THERE', 'THESE', 'THING', 'THINK', 'THIRD', 'THOSE', 'THREE', 'TODAY', 'TOTAL', 'TOUCH',
  'TRACE', 'TRACK', 'TRAIL', 'TRAIN', 'TRIAL', 'TRIED', 'TRIES', 'TRUTH', 'UNDER', 'UNTIL',
  'UPPER', 'USING', 'VALUE', 'VIDEO', 'VIEWS', 'VOICE', 'WATCH', 'WATER', 'WHERE', 'WHICH',
  'WHILE', 'WHITE', 'WHOLE', 'WHOSE', 'WIDTH', 'WORDS', 'WORKS', 'WORLD', 'WRITE', 'WRONG',
  'WROTE', 'YIELD', 'YOUNG',
  'ACROSS', 'ACTIVE', 'ALWAYS', 'AMOUNT', 'ANIMAL', 'ANSWER', 'AROUND', 'BARRIER', 'BEFORE',
  'BEHIND', 'BETTER', 'BEYOND', 'BRIGHT', 'CAMERA', 'CANVAS', 'CENTER', 'CHANGE', 'CIRCLE',
  'CLEAN', 'COLUMN', 'COMMON', 'CREATE', 'CURSOR', 'CUSTOM', 'DECODE', 'DESIGN', 'DETECT',
  'DEVICE', 'DIRECT', 'DOUBLE', 'DRIVEN', 'DURING', 'EASILY', 'EFFECT', 'ENERGY', 'ENGINE',
  'ENOUGH', 'ENTIRE', 'EXPORT', 'FACTOR', 'FAMILY', 'FINGER', 'FINISH', 'FOLLOW', 'FORMAT',
  'FUTURE', 'GENTLE', 'GLOBAL', 'GROUND', 'GROWTH', 'HANDLE', 'HAPPEN', 'HEIGHT', 'HIDDEN',
  'HIGHER', 'HOLDER', 'INSIDE', 'INVERT', 'ISLAND', 'ITSELF', 'JOINED', 'KERNEL', 'LAPTOP',
  'LAUNCH', 'LAYOUT', 'LENGTH', 'LETTER', 'LINEAR', 'LIQUID', 'LISTEN', 'LITTLE', 'LIVING',
  'LOCKED', 'MANUAL', 'MARGIN', 'MARKER', 'MATRIX', 'MATTER', 'MEDIUM', 'MEMORY', 'METHOD',
  'METRIC', 'MIDDLE', 'MINUTE', 'MIRROR', 'MOBILE', 'MODERN', 'MOMENT', 'MOTION', 'MOVING',
  'NARROW', 'NATURE', 'NEARBY', 'NORMAL', 'NOTICE', 'NUMBER', 'OBJECT', 'OFFICE', 'OFFSET',
  'ONLINE', 'OPTICS', 'OPTION', 'ORIGIN', 'OUTPUT', 'PENCIL', 'PEOPLE', 'PERIOD', 'PERSON',
  'PHRASE', 'PIXELS', 'PLANET', 'PLAYER', 'POINTS', 'POLICY', 'PORTAL', 'PROMPT', 'PROVEN',
  'PUBLIC', 'PURPLE', 'PYTHON', 'RADIUS', 'RANDOM', 'READER', 'REALLY', 'REASON', 'RECALL',
  'RECORD', 'REDUCE', 'REFINE', 'REGION', 'REMOTE', 'REMOVE', 'RENDER', 'REPEAT', 'REPORT',
  'RESULT', 'RETURN', 'REVEAL', 'REVIEW', 'ROBUST', 'SAMPLE', 'SAVING', 'SCHOOL', 'SCREEN',
  'SCRIPT', 'SCROLL', 'SEARCH', 'SECOND', 'SECRET', 'SECTOR', 'SELECT', 'SENSOR', 'SERIES',
  'SERVER', 'SHADOW', 'SHARED', 'SIGNAL', 'SILENT', 'SILVER', 'SIMPLE', 'SINGLE', 'SISTER',
  'SLIDER', 'SMOOTH', 'SOURCE', 'SPEECH', 'SPHERE', 'SPIRIT', 'SQUARE', 'STABLE', 'STATIC',
  'STATUS', 'STEADY', 'STREAM', 'STREET', 'STRIDE', 'STRING', 'STROKE', 'STRONG', 'STUDIO',
  'SUBMIT', 'SUBTLE', 'SUDDEN', 'SUMMIT', 'SUPPLY', 'SURELY', 'SWITCH', 'SYMBOL', 'SYSTEM',
  'TARGET', 'TAUGHT', 'TEMPLE', 'TENANT', 'TENDER', 'TESTED', 'THANKS', 'THEORY', 'THIRTY',
  'THOUGH', 'THREAD', 'THROWN', 'TIMING', 'TISSUE', 'TOWARD', 'TRACED', 'TRACKS', 'TRAVEL',
  'TREATY', 'TRIALS', 'TRYING', 'TUNING', 'TWELVE', 'TWENTY', 'UNABLE', 'UNIQUE', 'UNITED',
  'UNLESS', 'UNLIKE', 'UPDATE', 'UPLOAD', 'UPWARD', 'USEFUL', 'VALLEY', 'VARIED', 'VECTOR',
  'VENDOR', 'VERIFY', 'VERSUS', 'VESSEL', 'VIEWED', 'VIEWER', 'VISION', 'VISUAL', 'VOLUME',
  'WAITED', 'WALKED', 'WANDER', 'WARMTH', 'WEALTH', 'WEAPON', 'WEEKLY', 'WEIGHT', 'WINDOW',
  'WINNER', 'WINTER', 'WITHIN', 'WONDER', 'WOODEN', 'WORKER', 'WRITER', 'WRITES', 'YELLOW',
  'ACCURACY', 'ALGORITHM', 'BASELINE', 'BLINDFOLD', 'CALIBRATE', 'CARRIAGE', 'CHARACTER',
  'COMPUTER', 'CONFIDENCE', 'CONTRAST', 'DECODING', 'DETECTED', 'DOCUMENT', 'EQUATION',
  'ESTIMATE', 'EVIDENCE', 'EXAMPLES', 'EXCHANGE', 'EXERCISE', 'EXISTING', 'EXPLICIT',
  'EXPONENT', 'EXTERNAL', 'FEEDBACK', 'FILTERED', 'FLEXIBLE', 'FLOATING', 'FORECAST',
  'FUNCTION', 'GEOMETRY', 'GRADIENT', 'GRAPHICS', 'GUIDANCE', 'HANDWRITING', 'HARDWARE',
  'HEADLINE', 'HISTOGRAM', 'HORIZON', 'HYPOTHESIS', 'IDENTIFY', 'IMPROVED', 'INCREASE',
  'INDICATE', 'INDIRECT', 'INFINITY', 'INSIGHTS', 'INSTANCE', 'INTEGRAL', 'INTERACT',
  'INTEREST', 'INTERNAL', 'INTERVAL', 'INVERTED', 'KEYBOARD', 'KINEMATICS', 'LANGUAGE',
  'LEARNING', 'LEVERAGE', 'LIGHTING', 'LOCATION', 'MAGNETIC', 'MATERIAL', 'MEASURED',
  'MECHANIC', 'MESSAGES', 'METADATA', 'MINIMIZE', 'MODERATE', 'MOMENTUM', 'MONITOR',
  'MOVEMENT', 'MULTIPLE', 'NATIONAL', 'NEGATIVE', 'NETWORKS', 'NOTEBOOK', 'NUMERICAL',
  'OBSERVED', 'OBSTACLE', 'OPERATOR', 'OPPOSITE', 'ORIGINAL', 'OVERHEAD', 'OVERLAPS',
  'OVERVIEW', 'PAINTING', 'PARAGRAPH', 'PARALLEL', 'PARTICLE', 'PASSAGES', 'PASSAGE',
  'PATTERNS', 'PERCEIVE', 'PERSONAL', 'PERSPECTIVE', 'PHYSICAL', 'PHYSICS', 'PIPELINE',
  'PLATFORM', 'PLAYBACK', 'PLEASANT', 'POINTING', 'POLARITY', 'POSITION', 'POSITIVE',
  'POSSIBLE', 'PRACTICE', 'PRECISION', 'PREDICT', 'PRESENCE', 'PRESERVE', 'PRESSURE',
  'PREVIOUS', 'PRIMARY', 'PRIORITY', 'PROBABLE', 'PROBLEMS', 'PROCEEDS', 'PROCESS',
  'PRODUCED', 'PROGRESS', 'PROJECT', 'PROJECTS', 'PROPERTY', 'PROPOSAL', 'PROTOCOL',
  'PROVIDED', 'PROVIDER', 'PROVINCE', 'PROXIMITY', 'PUBLISHED', 'PURCHASE', 'PURPOSES',
  'QUANTITY', 'QUESTION', 'QUIETEST', 'QUOTIENT', 'RADIATOR', 'REACTION', 'READABLE',
  'READINGS', 'REALIZED', 'RECEIVED', 'RECENTLY', 'RECOGNIZE', 'RECORDED', 'RECORDER',
  'RECOVERY', 'REDUCING', 'REFERRED', 'REFLECTS', 'REGIONAL', 'REGISTER', 'RELATION',
  'RELATIVE', 'RELEASED', 'RELEVANT', 'RELIABLE', 'REMAINED', 'REMEMBER', 'REMOTELY',
  'REPEATED', 'REPLACED', 'REPORTED', 'REPORTER', 'REQUIRED', 'REQUIRES', 'RESEARCH',
  'RESERVED', 'RESIDENT', 'RESIGNED', 'RESISTED', 'RESOLVED', 'RESOURCE', 'RESPECTS',
  'RESPONDS', 'RESPONSE', 'RESTORED', 'RESULTED', 'RETAINED', 'RETIRED', 'RETRIEVE',
  'RETURNED', 'REVEALED', 'REVENUES', 'REVERSED', 'REVIEWED', 'REVISION', 'RIGIDITY',
  'ROTATING', 'ROTATION', 'ROUNDING', 'ROUTINES', 'SAMPLING', 'SCENARIO', 'SCHEDULE',
  'SCHOLARS', 'SCIENCES', 'SCIENCE', 'SCIENTIFIC', 'SCRIBBLE', 'SEAMLESS', 'SEARCHED',
  'SEASONAL', 'SECONDLY', 'SECTIONS', 'SECURITY', 'SEGMENTS', 'SELECTED', 'SELECTOR',
  'SEMANTIC', 'SENSIBLE', 'SENTENCE', 'SENTENCES', 'SEPARATE', 'SEQUENCE', 'SESSIONS',
  'SETTINGS', 'SETTLING', 'SEVERAL', 'SHADOWED', 'SHAPINGS', 'SHARINGS', 'SHIFTING',
  'SHIPPING', 'SHORTAGE', 'SHORTCUT', 'SHOULDER', 'SHOWCASE', 'SIDEWAYS', 'SIGHTING',
  'SIGNALED', 'SILENTLY', 'SIMILAR', 'SIMULATE', 'SIMULATOR', 'SITUATED', 'SKELETON',
  'SKETCHED', 'SLIGHTLY', 'SMOOTHED', 'SNAPSHOT', 'SOFTWARE', 'SOLUTION', 'SOMEDAY',
  'SOMEHOW', 'SOMEONE', 'SOMETHING', 'SOMETIMES', 'SOMEWHAT', 'SOOTHING', 'SOUTHERN',
  'SPACINGS', 'SPEAKING', 'SPECIFIC', 'SPECTRUM', 'SPEEDING', 'SPELLING', 'SPENDING',
  'SPLITTER', 'SPOKEMAN', 'STABILIZE', 'STANDARD', 'STANDING', 'STARTING', 'STATION',
  'STATISTICS', 'STEADILY', 'STEPPING', 'STIMULUS', 'STOPPING', 'STORAGES', 'STRAIGHT',
  'STRATEGY', 'STREAMED', 'STRENGTH', 'STRESSED', 'STRICTLY', 'STRIKING', 'STRONGLY',
  'STRUCK', 'STRUCTURE', 'STUDENTS', 'STUDIED', 'STUDIOUS', 'STUNNING', 'STYLIZED',
  'SUBJECTS', 'SUBPIXEL', 'SUBTRACT', 'SUBURBAN', 'SUCCEEDS', 'SUDDENLY', 'SUFFERED',
  'SUGGESTS', 'SUITABLE', 'SUMMARIES', 'SUMMARY', 'SUNLIGHT', 'SUPERIOR', 'SUPPLIED',
  'SUPPLIES', 'SUPPORTS', 'SUPPOSED', 'SURFACES', 'SURGICAL', 'SURPRISE', 'SURROUND',
  'SURVIVAL', 'SURVIVED', 'SUSPENSE', 'SUSPECTS', 'SUSTAINS', 'SWEEPING', 'SWITCHED',
  'SWITCHES', 'SYMBOLIC', 'SYMMETRY', 'SYMPATHY', 'SYNDROME', 'SYNOPSIS', 'SYNTHETIC',
  'SYSTEMIC', 'TABLETOP', 'TACTICAL', 'TAILORED', 'TALENTED', 'TANGIBLE', 'TARGETED',
  'TEACHING', 'TEAMWORK', 'TECHNICAL', 'TECHNIQUE', 'TELEMETRY', 'TEMPLATE', 'TEMPORAL',
  'TENDENCY', 'TERMINAL', 'TERRIFIC', 'TEXTBOOK', 'TEXTURAL', 'TEXTURES', 'THANKFUL',
  'THEATERS', 'THEMATIC', 'THEORIES', 'THERAPIST', 'THEREBY', 'THEREFORE', 'THERMAL',
  'THINKING', 'THOROUGH', 'THOUGHTS', 'THOUSAND', 'THREADED', 'THREATEN', 'THRESHOLD',
  'THRILLED', 'THRIVING', 'THROUGHOUT', 'THROWING', 'THUMBS', 'TIMELINE', 'TIMELESS',
  'TINY', 'TOGETHER', 'TOLERANT', 'TOLERATE', 'TOMORROW', 'TONALITY', 'TOPOLOGY',
  'TOUCHING', 'TOUGHEST', 'TOWERING', 'TRACKERS', 'TRACKING', 'TRAILING', 'TRAINERS',
  'TRAINING', 'TRAJECTORY', 'TRANSFER', 'TRANSFORM', 'TRANSIENT', 'TRANSIT', 'TRANSLATE',
  'TRANSMIT', 'TRANSPARENT', 'TRANSPORT', 'TRAVERSE', 'TREASURE', 'TREATISE', 'TREATING',
  'TREMENDOUS', 'TRENDING', 'TRIANGLE', 'TRIGGERS', 'TRILLION', 'TRIMMINGS', 'TRIUMPHS',
  'TROPICAL', 'TROUBLED', 'TROUBLES', 'TRUCKING', 'TRUTHFUL', 'TUMBLING', 'TUTORIAL',
  'TWILIGHT', 'TWISTING', 'TYPICAL', 'TYPING', 'ULTIMATE', 'UMBRELLA', 'UNBROKEN',
  'UNCERTAIN', 'UNCOMMON', 'UNDERGO', 'UNDERLINE', 'UNDERWAY', 'UNENDING', 'UNEVENLY',
  'UNFAIRLY', 'UNFOLDED', 'UNIFORMS', 'UNINJURED', 'UNIVERSE', 'UNKNOWN', 'UNLIKELY',
  'UNLIMITED', 'UNLOADED', 'UNLOCKED', 'UNMARKED', 'UNMASKED', 'UNMOVING', 'UNNAMED',
  'UNOPENED', 'UNPACKED', 'UNPLACED', 'UNPROVEN', 'UNREAL', 'UNSCALED', 'UNSEEN',
  'UNSETTLE', 'UNSIGNED', 'UNSTABLE', 'UNSTEADY', 'UNTANGLE', 'UNTAPPED', 'UNTESTED',
  'UNTIMELY', 'UNTITLED', 'UNTRACED', 'UNUSUAL', 'UNVEILED', 'UNWANTED', 'UNWARPED',
  'UPCOMING', 'UPDATED', 'UPDATING', 'UPGRADED', 'UPGRADES', 'UPHEAVAL', 'UPLIFTED',
  'UPLOADED', 'UPRIGHTS', 'UPRISING', 'UPSTAIRS', 'UPSTREAM', 'UPWARDLY', 'USABILITY',
  'USERBASE', 'USERNAME', 'USUAL', 'USUALLY', 'UTILITY', 'UTILIZED', 'VACATION',
  'VALIDATE', 'VALUABLE', 'VALUATED', 'VARIABLE', 'VARIANCE', 'VARIANTS', 'VARIATION',
  'VARIETAL', 'VARIETY', 'VARIOUS', 'VELOCITY', 'VERIFIED', 'VERIFIER', 'VERTICAL',
  'VIBRANCY', 'VICINITY', 'VICTORIA', 'VIDEOCAM', 'VIEWABLE', 'VIEWFINDER', 'VIEWING',
  'VIEWPORT', 'VIGOROUS', 'VINTAGES', 'VIOLATED', 'VIRTUAL', 'VISIBILITY', 'VISIBLE',
  'VISIBLY', 'VISITING', 'VISITORS', 'VISUALIZE', 'VITALLY', 'VIVIDLY', 'VOCABULARY',
  'VOCALIZE', 'VOLATILE', 'VOLTAGES', 'VOLUMETRIC', 'VOLUNTARY', 'VOUCHERS', 'VOYAGERS',
  'WAGERING', 'WAITLIST', 'WAKENING', 'WALKABLE', 'WALKWAYS', 'WALLPAPER', 'WANDERED',
  'WANDERER', 'WARNINGS', 'WARRANTY', 'WATCHFUL', 'WATCHING', 'WATERWAY', 'WAVEFORM',
  'WAVERING', 'WEAKENED', 'WEAKNESS', 'WEARABLE', 'WEATHERS', 'WEBCAMS', 'WEBCAM',
  'WEBPAGES', 'WEBSITES', 'WEDDINGS', 'WEEKENDS', 'WEIGHING', 'WEIGHTED', 'WELCOMED',
  'WELCOMES', 'WELLNESS', 'WESTERLY', 'WHATEVER', 'WHEELED', 'WHENEVER', 'WHEREBY',
  'WHEREVER', 'WHISPER', 'WHISTLED', 'WHITENED', 'WHOLEHEARTED', 'WHOLESALE', 'WIDENING',
  'WIDESPREAD', 'WILDFIRE', 'WILDLIFE', 'WILLINGLY', 'WILLOWS', 'WINDING', 'WINDOWED',
  'WINDWARD', 'WINGS', 'WINNINGS', 'WIRELESS', 'WISELY', 'WISHING', 'WITHDRAW',
  'WITHHELD', 'WITHHOLD', 'WITNESS', 'WOBBLING', 'WONDROUS', 'WOODLAND', 'WOODWORK',
  'WORDINGS', 'WORKABLE', 'WORKBOOK', 'WORKDAYS', 'WORKFLOW', 'WORKLOAD', 'WORKROOM',
  'WORKSHOP', 'WORKSITE', 'WORLDWIDE', 'WORRYING', 'WORSHIP', 'WORTHIER', 'WORTHILY',
  'WRAPPING', 'WRESTLED', 'WRIGGLED', 'WRINKLED', 'WRIST', 'WRITINGS', 'WRITING',
  'WRITTEN', 'WRONGFUL', 'YEARBOOK', 'YEARLONG', 'YEARNING', 'YIELDING', 'YOUNGER',
  'YOUTHFUL', 'ZEALOUS', 'ZENITHS', 'ZEROED', 'ZIGZAG', 'ZONING', 'ZOOMING',
]);

// Index lexicon by length for fast candidate scoring
const LEXICON_BY_LEN = new Map();
for (const word of LEXICON) {
  const len = word.length;
  if (!LEXICON_BY_LEN.has(len)) LEXICON_BY_LEN.set(len, []);
  LEXICON_BY_LEN.get(len).push(word);
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function strokesToCloud(strokes, n = NUM_POINTS) {
  const flat = [];
  let totalLen = 0;
  for (let sIdx = 0; sIdx < strokes.length; sIdx++) {
    const s = strokes[sIdx];
    for (let i = 1; i < s.length; i++) {
      totalLen += dist(s[i - 1], s[i]);
    }
  }
  if (totalLen < 1e-6) return null;

  const interval = totalLen / (n - 1);
  let accum = 0;

  for (let sIdx = 0; sIdx < strokes.length; sIdx++) {
    const s = strokes[sIdx];
    if (s.length === 0) continue;
    if (flat.length === 0) {
      flat.push({ x: s[0].x, y: s[0].y, id: sIdx });
    }
    let prev = { x: s[0].x, y: s[0].y };
    for (let i = 1; i < s.length; i++) {
      const cur = s[i];
      let d = dist(prev, cur);
      while (accum + d >= interval && flat.length < n) {
        const t = (interval - accum) / Math.max(1e-6, d);
        const np = {
          x: prev.x + t * (cur.x - prev.x),
          y: prev.y + t * (cur.y - prev.y),
          id: sIdx,
        };
        flat.push(np);
        prev = np;
        d = dist(prev, cur);
        accum = 0;
      }
      accum += d;
      prev = cur;
    }
  }

  while (flat.length < n && flat.length > 0) {
    const last = flat[flat.length - 1];
    flat.push({ x: last.x, y: last.y, id: last.id });
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of flat) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const scale = Math.max(1e-4, maxX - minX, maxY - minY);
  let cx = 0, cy = 0;
  const norm = flat.map((p) => {
    const nx = (p.x - minX) / scale;
    const ny = (p.y - minY) / scale;
    cx += nx;
    cy += ny;
    return { x: nx, y: ny, id: p.id };
  });
  cx /= norm.length;
  cy /= norm.length;
  for (const p of norm) {
    p.x -= cx;
    p.y -= cy;
  }
  return norm;
}

function cloudDistance(pts1, pts2, start) {
  const n = pts1.length;
  const matched = new Uint8Array(n);
  let sum = 0;
  let i = start;
  let step = 0;

  do {
    let minD = Infinity;
    let bestJ = -1;
    for (let j = 0; j < n; j++) {
      if (!matched[j]) {
        const d = dist(pts1[i], pts2[j]);
        if (d < minD) {
          minD = d;
          bestJ = j;
        }
      }
    }
    if (bestJ !== -1) {
      matched[bestJ] = 1;
      const weight = 1 - step / n;
      sum += weight * minD;
    }
    i = (i + 1) % n;
    step++;
  } while (i !== start);

  return sum;
}

function greedyCloudMatch(pts1, pts2) {
  const n = pts1.length;
  const step = Math.max(1, Math.floor(Math.pow(n, 0.5)));
  let minD = Infinity;
  for (let i = 0; i < n; i += step) {
    const d1 = cloudDistance(pts1, pts2, i);
    const d2 = cloudDistance(pts2, pts1, i);
    if (d1 < minD) minD = d1;
    if (d2 < minD) minD = d2;
  }
  return minD;
}

export class LocalPassageRecognizer {
  constructor() {
    this.builtinTemplates = [];
    this.customTemplates = [];
    this.useLexicon = true;
    this.initBuiltins();
    this.loadCustomTemplates();
  }

  initBuiltins() {
    this.builtinTemplates = [];
    for (const [label, glyphStrokes] of Object.entries(GLYPHS)) {
      const strokes = glyphStrokes.map((st) => st.map(([x, y]) => ({ x, y })));
      const cloud = strokesToCloud(strokes, NUM_POINTS);
      if (cloud) {
        this.builtinTemplates.push({ label, cloud, custom: false });
      }
    }
  }

  loadCustomTemplates() {
    try {
      const raw = localStorage.getItem(CUSTOM_TEMPLATES_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) this.customTemplates = parsed;
      }
    } catch {
      this.customTemplates = [];
    }
  }

  saveCustomTemplates() {
    try {
      localStorage.setItem(CUSTOM_TEMPLATES_KEY, JSON.stringify(this.customTemplates));
    } catch {
      // Ignore quota errors
    }
  }

  addCustomTemplate(label, strokes) {
    const clean = (label || '').trim().toUpperCase().slice(0, 12);
    if (!clean || !strokes || strokes.length === 0) return false;
    const cloud = strokesToCloud(strokes, NUM_POINTS);
    if (!cloud) return false;
    this.customTemplates.push({
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      label: clean,
      cloud,
      custom: true,
      createdAt: new Date().toISOString(),
    });
    this.saveCustomTemplates();
    return true;
  }

  deleteCustomTemplate(id) {
    this.customTemplates = this.customTemplates.filter((t) => t.id !== id);
    this.saveCustomTemplates();
  }

  clearCustomTemplates() {
    this.customTemplates = [];
    this.saveCustomTemplates();
  }

  recognizeCharacter(strokes) {
    const cloud = strokesToCloud(strokes, NUM_POINTS);
    if (!cloud) return [];

    const all = [...this.customTemplates, ...this.builtinTemplates];
    const bestByLabel = new Map();

    for (const tpl of all) {
      let d = greedyCloudMatch(cloud, tpl.cloud);
      if (tpl.custom) d *= 0.86;
      const prev = bestByLabel.get(tpl.label);
      if (!prev || d < prev.distance) {
        bestByLabel.set(tpl.label, { label: tpl.label, distance: d, custom: tpl.custom });
      }
    }

    const ranked = Array.from(bestByLabel.values()).sort((a, b) => a.distance - b.distance);
    return ranked.slice(0, 8).map((item) => ({
      label: item.label,
      confidence: Math.round(Math.max(4, Math.min(99, 100 * Math.exp(-item.distance * 0.28)))),
      distance: item.distance,
      custom: item.custom,
    }));
  }

  /**
   * Segment a single notebook line's strokes into Words -> Characters.
   */
  segmentLineIntoWords(strokes) {
    if (!strokes || strokes.length === 0) return [];

    const boxes = strokes.map((s) => {
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const p of s) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }
      return {
        stroke: s,
        minX,
        maxX,
        minY,
        maxY,
        w: maxX - minX,
        h: maxY - minY,
      };
    });

    // Use robust median stroke height (instead of full max-min range) so a single
    // tall descender like 'g' or 'y' does not loosen word-spacing thresholds!
    const heights = boxes.map((b) => b.h).filter((h) => h > 0.004).sort((a, b) => a - b);
    let gMinY = Infinity, gMaxY = -Infinity;
    for (const b of boxes) {
      if (b.minY < gMinY) gMinY = b.minY;
      if (b.maxY > gMaxY) gMaxY = b.maxY;
    }
    const medStrokeH = heights.length > 0 ? heights[Math.floor(heights.length * 0.65)] : gMaxY - gMinY;
    const lineHeight = Math.max(0.02, Math.min(gMaxY - gMinY, medStrokeH * 1.45));

    // 1. Sort left-to-right and cluster overlapping/very-close strokes into Characters
    boxes.sort((a, b) => a.minX - b.minX);
    const charMergeTol = lineHeight * 0.14;
    const chars = [];

    for (const b of boxes) {
      const last = chars[chars.length - 1];
      if (!last) {
        chars.push({ minX: b.minX, maxX: b.maxX, strokes: [b.stroke] });
      } else {
        const gap = b.minX - last.maxX;
        const mergedSpan = Math.max(last.maxX, b.maxX) - Math.min(last.minX, b.minX);
        if (gap <= charMergeTol && mergedSpan <= lineHeight * 1.12) {
          last.minX = Math.min(last.minX, b.minX);
          last.maxX = Math.max(last.maxX, b.maxX);
          last.strokes.push(b.stroke);
        } else {
          chars.push({ minX: b.minX, maxX: b.maxX, strokes: [b.stroke] });
        }
      }
    }

    if (chars.length <= 1) return [chars];

    // 2. Group Characters into Words using adaptive horizontal gap threshold
    const gaps = [];
    for (let i = 1; i < chars.length; i++) {
      gaps.push(Math.max(0, chars[i].minX - chars[i - 1].maxX));
    }
    const positiveGaps = gaps.filter((g) => g > 0.001).sort((a, b) => a - b);
    const medianGap = positiveGaps.length > 0 ? positiveGaps[Math.floor(positiveGaps.length * 0.42)] : lineHeight * 0.25;
    const wordSpaceThreshold = Math.max(lineHeight * 0.50, medianGap * 2.15);

    const words = [[chars[0]]];
    for (let i = 1; i < chars.length; i++) {
      const gap = chars[i].minX - chars[i - 1].maxX;
      if (gap > wordSpaceThreshold) {
        words.push([chars[i]]);
      } else {
        words[words.length - 1].push(chars[i]);
      }
    }

    return words;
  }

  /**
   * Conservative lexicon rescorer:
   * Only nudges genuinely ambiguous single-letter geometric ties (rank <= 3, tiny
   * distance delta) so out-of-vocabulary words (e.g. "BROWN", "FOX", "WAS") are
   * never corrupted into unrelated dictionary words ("SCALE", "FAR", "HAS").
   */
  rescoreWordLattice(charCandidateLists) {
    const rawWord = charCandidateLists.map((c) => c[0]?.label || '?').join('');
    const len = charCandidateLists.length;

    if (!this.useLexicon || len < 2) {
      return { word: rawWord, rawWord, rescored: false };
    }

    // If raw top-1 is already in lexicon, keep it immediately!
    if (LEXICON.has(rawWord)) {
      return { word: rawWord, rawWord, rescored: false };
    }

    const dictWords = LEXICON_BY_LEN.get(len);
    if (!dictWords || dictWords.length === 0) {
      return { word: rawWord, rawWord, rescored: false };
    }

    // Build lookup maps per character slot (strictly top-4 geometric candidates)
    const slotMaps = charCandidateLists.map((cands) => {
      const m = new Map();
      cands.slice(0, 4).forEach((c, rank) => {
        m.set(c.label, { dist: c.distance, rank });
      });
      return m;
    });

    const rawTotalDist = charCandidateLists.reduce((acc, c) => acc + (c[0]?.distance ?? 4), 0);
    const maxChangedSlots = len <= 4 ? 1 : 2;
    const maxSlotDelta = 0.34; // Only override a slot if candidate is geometrically close to top-1
    const maxAllowedPenalty = Math.min(len * 0.20, 0.72);

    let bestWord = rawWord;
    let bestScore = Infinity;

    for (const candidateWord of dictWords) {
      let score = 0;
      let changedSlots = 0;
      let rejected = false;

      for (let i = 0; i < len; i++) {
        const ch = candidateWord[i];
        const hit = slotMaps[i].get(ch);
        if (!hit) {
          // Never invent letters outside top-4 geometric candidates
          rejected = true;
          break;
        }
        const top1Dist = charCandidateLists[i][0]?.distance ?? 4;
        const delta = hit.dist - top1Dist;
        if (hit.rank > 0) {
          changedSlots++;
          // Reject if too many letters differ, or if overriding a confident top-1 letter
          if (changedSlots > maxChangedSlots || hit.rank > 2 || delta > maxSlotDelta) {
            rejected = true;
            break;
          }
          if (top1Dist < 0.85 && delta > 0.16) {
            rejected = true;
            break;
          }
        }
        score += hit.dist;
      }

      if (rejected) continue;

      if (score < bestScore) {
        bestScore = score;
        bestWord = candidateWord;
      }
    }

    if (bestWord !== rawWord && bestScore <= rawTotalDist + maxAllowedPenalty) {
      return { word: bestWord, rawWord, rescored: true };
    }

    return { word: rawWord, rawWord, rescored: false };
  }

  /**
   * Decode an entire multi-line passage:
   * Input: array of { lineNumber, strokes } from PassageKinematicsRecorder.getPassageLines()
   */
  decodePassage(passageLines) {
    if (!passageLines || passageLines.length === 0) {
      return {
        text: '',
        rawText: '',
        confidence: 0,
        lineResults: [],
        wordCount: 0,
        charCount: 0,
      };
    }

    const lineResults = [];
    let totalConf = 0;
    let charCount = 0;
    let wordCount = 0;

    for (const pl of passageLines) {
      const wordGroups = this.segmentLineIntoWords(pl.strokes);
      const decodedWords = [];
      const rawWords = [];

      for (const charClusters of wordGroups) {
        const candLists = charClusters.map((cc) => this.recognizeCharacter(cc.strokes));
        for (const cl of candLists) {
          if (cl[0]) {
            totalConf += cl[0].confidence;
            charCount++;
          }
        }
        const { word, rawWord } = this.rescoreWordLattice(candLists);
        decodedWords.push(word);
        rawWords.push(rawWord);
        wordCount++;
      }

      lineResults.push({
        lineNumber: pl.lineNumber,
        text: decodedWords.join(' '),
        rawText: rawWords.join(' '),
        wordCount: decodedWords.length,
      });
    }

    return {
      text: lineResults.map((l) => l.text).join('\n'),
      rawText: lineResults.map((l) => l.rawText).join('\n'),
      confidence: charCount > 0 ? Math.round(totalConf / charCount) : 0,
      lineResults,
      wordCount,
      charCount,
    };
  }
}

/**
 * Gemini 4 Neon Passage Reader (via local `agy` CLI bridge in server.mjs)
 * No Gemini API key required — sends the blindfolded multi-line Passage Sheet PNG
 * to the local /api/decode-neon endpoint backed by the signed-in `agy` CLI.
 */
export async function decodePassageWithNeon({
  model = 'gemini-4-neon-low',
  sheetDataUrl,
  stats = {},
}) {
  const response = await fetch('/api/decode-neon', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-PenTop-Client': '1',
    },
    body: JSON.stringify({
      model,
      sheetDataUrl,
      stats,
    }),
  });

  const data = await response.json().catch(() => null);
  if (!response.ok || !data?.ok) {
    throw new Error(data?.error || `Neon decode failed (${response.status})`);
  }

  return {
    passage: String(data.passage || '').trim(),
    confidence: Number(data.confidence) || 0,
    notes: String(data.notes || '').trim(),
    model: data.model || model,
    durationSeconds: Number(data.durationSeconds || 0),
    stats,
  };
}
