#!/usr/bin/env python3
"""
Build a clean 30,000-word written-English prose lexicon (`models/lexicon-50k.json`)
for CTC prefix beam search in both Python and browser JS.

Shared corpus & zero-leakage helpers in this module are also imported by
`ml/build_wordlm.py` (CSR Modified Kneser-Ney word bigram LM) and `ml/build_lm.py`.

Sources (clean public written-English prose + scrubbed OpenSubtitles unigram blend):
  - WikiText-103 raw shard 0 train (`ml/data/lm_corpora/wikitext103_train_0.parquet`, CC BY-SA 3.0)
  - NLTK Brown, Project Gutenberg, ABC News 2006, Reuters-21578, WebText,
    Inaugural Addresses, State of the Union (`ml/data/lm_corpora/nltk_data`)
  - PenPal train split (`ml/data/penpal_prepared.pt`, MIT)
  - Scrubbed OpenSubtitles frequencies (`ml/data/en_50k.txt`, CC BY-SA 4.0) blended at 22%
    so modern conversational words and contractions stay well-ranked while written prose
    ("the" #1) anchors the distribution.

Strict zero-leakage hygiene:
  Drops ANY corpus sentence that matches or shares ANY 4-word contiguous run with:
    - ALL held-out BRUSH val_phrases (`v2_dataset.pt["val_phrases"]`, dev + test writers)
    - ALL held-out PenPal val lines (`penpal_prepared.pt["val"]`, dev + test styles)
    - ALL 50 PenTop practice/eval deck prompts (`PERSONAL_FT_PROMPTS` in `js/app.js`)

Pure digit tokens (0-9, 10, 2026, ...) are excluded from `lexicon-50k.json` because
1-6 digit numbers are handled cleanly by the 0-KB geometric `<NUM>` state in
`LineLanguageModel` / `WordLexicon` and mapped to `<NUM>` in `models/wordlm.bin`.

Output: ../models/lexicon-50k.json  (exact schema: {count, words, logp100})
"""
import collections
import html
import json
import math
import re
from pathlib import Path

from model import normalize_target_text

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data"
CORPORA_DIR = DATA / "lm_corpora"
NLTK_DATA_DIR = CORPORA_DIR / "nltk_data"
WIKITEXT_PARQUET = CORPORA_DIR / "wikitext103_train_0.parquet"
FREQ_IN = DATA / "en_50k.txt"
LEX_OUT = ROOT / "models" / "lexicon-50k.json"
DICT_DIR = Path("/usr/share/dict")

# Split-off negation stems in OpenSubtitles ("don 't" -> "don't")
NT = dict(
    don="don't", didn="didn't", isn="isn't", doesn="doesn't", wasn="wasn't",
    couldn="couldn't", wouldn="wouldn't", shouldn="shouldn't", hasn="hasn't",
    haven="haven't", hadn="hadn't", aren="aren't", weren="weren't", ain="ain't",
    mustn="mustn't", needn="needn't",
)

# Split-off contraction endings in OpenSubtitles (rough shares; order of magnitude only)
ENDINGS = {
    "'m": {"i'm": 1.0},
    "'s": {
        "it's": .24, "that's": .18, "what's": .09, "he's": .11, "she's": .055,
        "let's": .055, "there's": .06, "who's": .022, "here's": .022, "where's": .016,
        "how's": .008, "everything's": .003, "one's": .002, "today's": .001,
        "when's": .001, "why's": .001, "everyone's": .001, "someone's": .001,
        "nobody's": .0008, "nothing's": .0008, "something's": .0008, "life's": .0008,
        "world's": .0008, "god's": .001, "man's": .0008, "mom's": .0008, "dad's": .0008,
        "tomorrow's": .0005, "tonight's": .0005, "year's": .0005,
    },
    "'re": {"you're": .56, "we're": .24, "they're": .17, "who're": .005, "there're": .005},
    "'ll": {
        "i'll": .48, "you'll": .16, "we'll": .15, "he'll": .06, "she'll": .03,
        "it'll": .04, "they'll": .05, "that'll": .02, "there'll": .005, "who'll": .005,
    },
    "'ve": {
        "i've": .50, "you've": .24, "we've": .17, "they've": .06,
        "could've": .008, "would've": .008, "should've": .006, "might've": .003, "must've": .003,
    },
    "'d": {
        "i'd": .42, "you'd": .18, "he'd": .12, "she'd": .07, "we'd": .07,
        "they'd": .05, "it'd": .02, "that'd": .02, "there'd": .01, "who'd": .01, "what'd": .01,
    },
}

# Additional valid contractions that may not be reconstructed from split fragments
EXTRA_CONTRACTIONS = {
    "o'clock": 8000,
    "y'all": 3000,
    "ma'am": 6000,
    "shan't": 800,
    "mightn't": 600,
    "anyone's": 2500,
    "anything's": 2000,
    "where'd": 3000,
    "how'd": 3000,
    "what'll": 1500,
    "who've": 1500,
    "here're": 800,
}

# Strict whitelist for 1-letter and 2-letter alphabetic words
VALID_1 = {"a", "i"}
VALID_2 = {
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in",
    "is", "it", "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to",
    "up", "us", "we",
    # Common valid 2-letter titles / standard abbreviations / words
    "mr", "ms", "dr", "tv", "pm", "id", "ad", "ex", "ox", "ax", "pi", "vs",
    "ai", "uk", "eu", "pc", "cd", "dj",
}

# Curated modern / everyday 3-letter words, standard names/months/days & acronyms
MODERN_3_WHITELIST = {
    "ace", "act", "add", "ado", "aft", "age", "ago", "aid", "aim", "air", "ale", "all",
    "alp", "alt", "amp", "amy", "ana", "and", "ann", "ant", "any", "ape", "api", "app",
    "apr", "apt", "arc", "are", "ark", "arm", "art", "ash", "ask", "asp", "ate", "atm",
    "aug", "awe", "axe", "aye", "baa", "bad", "bag", "ban", "bar", "bat", "bay", "bed",
    "bee", "beg", "ben", "bet", "bib", "bid", "big", "bin", "bio", "bit", "biz", "boa",
    "bob", "bog", "boo", "bop", "bot", "bow", "box", "boy", "bra", "bro", "bud", "bug",
    "bum", "bun", "bus", "but", "buy", "bye", "cab", "cal", "cam", "can", "cap", "car",
    "cat", "caw", "cdc", "ceo", "cfo", "chi", "cia", "cli", "cob", "cod", "cog", "col",
    "con", "coo", "cop", "cot", "cow", "cox", "coy", "cpu", "cry", "css", "cto", "cub",
    "cud", "cue", "cup", "cut", "dab", "dad", "dam", "dan", "day", "dec", "den", "dev",
    "dew", "did", "die", "dig", "dim", "din", "dip", "diy", "dmv", "dna", "dns", "doc",
    "doe", "dog", "don", "dot", "dry", "dub", "dud", "due", "dug", "duo", "dvd", "dye",
    "ear", "eat", "ebb", "eco", "eel", "egg", "ego", "elf", "eli", "elk", "elm", "emu",
    "end", "eon", "epa", "era", "ere", "erg", "err", "eta", "eva", "eve", "ewe", "eye",
    "fad", "fam", "fan", "faq", "far", "fat", "fax", "fbi", "fda", "feb", "fed", "fee",
    "fen", "few", "fib", "fig", "fin", "fir", "fit", "fix", "flu", "fly", "fob", "foe",
    "fog", "for", "fox", "fri", "fry", "fun", "fur", "fyi", "gab", "gag", "gal", "gap",
    "gas", "gay", "gee", "gel", "gem", "gen", "geo", "get", "ghz", "gif", "gig", "gin",
    "gnu", "gob", "god", "got", "gps", "gpu", "gui", "gum", "gun", "gus", "gut", "guy",
    "gym", "had", "hag", "hal", "ham", "has", "hat", "hay", "hem", "hen", "her", "hew",
    "hex", "hey", "hid", "him", "hip", "his", "hit", "hob", "hod", "hoe", "hog", "hop",
    "hot", "how", "hub", "hue", "hug", "huh", "hum", "hut", "ian", "ice", "icy", "ill",
    "imp", "ink", "inn", "ion", "ios", "iot", "irk", "irs", "its", "ivy", "jab", "jag",
    "jam", "jan", "jar", "jaw", "jay", "jet", "jig", "jim", "job", "joe", "jog", "jon",
    "jot", "joy", "jpg", "jug", "jul", "jun", "kay", "keg", "ken", "key", "kid", "kim",
    "kin", "kit", "kwh", "lab", "lad", "lag", "lap", "las", "law", "lax", "lay", "lbs",
    "lcd", "lea", "led", "lee", "leg", "leo", "let", "lid", "lie", "lil", "lip", "lit",
    "liz", "lob", "log", "lol", "loo", "lop", "los", "lot", "lou", "low", "lug", "lux",
    "lye", "mac", "mad", "mag", "man", "map", "mar", "mat", "maw", "max", "may", "meg",
    "mel", "men", "met", "mew", "mhz", "mic", "mid", "min", "mix", "mob", "mod", "mom",
    "mon", "mop", "mow", "mph", "mrs", "mud", "mug", "mum", "nab", "nag", "nap", "nay",
    "ned", "neo", "net", "new", "nib", "nil", "nip", "nit", "nix", "nod", "non", "nor",
    "not", "nov", "now", "nsa", "nub", "nun", "nut", "nyc", "oaf", "oak", "oar", "oat",
    "oct", "odd", "ode", "off", "oft", "ohm", "oil", "old", "one", "ops", "opt", "orb",
    "ore", "our", "out", "ova", "owe", "owl", "own", "pad", "pal", "pam", "pan", "pap",
    "par", "pat", "paw", "pay", "pdf", "pea", "peg", "pen", "pep", "per", "pet", "pew",
    "phi", "pic", "pie", "pig", "pin", "pit", "ply", "png", "pod", "pop", "pot", "pow",
    "pox", "pre", "pro", "pry", "psi", "pub", "pug", "pun", "pup", "pus", "put", "rag",
    "ram", "ran", "rap", "rat", "raw", "ray", "red", "ref", "rep", "rev", "rex", "rgb",
    "rho", "rib", "rid", "rig", "rim", "rio", "rip", "rna", "rob", "rod", "roe", "ron",
    "rot", "row", "roy", "rpm", "rub", "rue", "rug", "rum", "run", "rut", "rye", "sac",
    "sad", "sag", "sam", "san", "sap", "sat", "saw", "sax", "say", "sdk", "sea", "sec",
    "see", "sep", "set", "sew", "sex", "she", "shy", "sic", "sim", "sin", "sip", "sir",
    "sis", "sit", "six", "ski", "sky", "sly", "sob", "sod", "son", "sop", "sot", "sow",
    "soy", "spa", "spy", "sql", "ssd", "sty", "sub", "sue", "sum", "sun", "sup", "suv",
    "tab", "tad", "tag", "tan", "tap", "tar", "tat", "tau", "tax", "tbd", "tea", "ted",
    "ten", "the", "thu", "thy", "tic", "tie", "tim", "tin", "tip", "toe", "tom", "ton",
    "too", "top", "tot", "tow", "toy", "tri", "try", "tsa", "tub", "tue", "tug", "two",
    "ugh", "uni", "url", "urn", "usa", "usb", "use", "val", "van", "vat", "vet", "vex",
    "via", "vid", "vie", "vip", "vol", "vow", "vox", "vpn", "wad", "wag", "wan", "war",
    "was", "wav", "wax", "way", "web", "wed", "wee", "wet", "who", "why", "wig", "win",
    "wit", "wiz", "woe", "wok", "won", "woo", "wow", "wry", "xml", "yak", "yam", "yap",
    "yaw", "yay", "yea", "yen", "yep", "yes", "yet", "yew", "yin", "yon", "you", "yup",
    "zag", "zap", "zen", "zig", "zip", "zoo",
}

# Real everyday words that are massively over-represented in OpenSubtitles closed captions:
# keep ONLY if genuinely present in written prose, using prose-only frequency (zero subtitle boost).
PROSE_ONLY_FREQ = {
    "music", "laughs", "laughing", "applause", "whispering", "whispers",
    "screaming", "screams", "coughing", "coughs", "sobbing", "cheering",
    "cheers", "clapping", "knocking", "ringing", "barking", "crying",
}

# Explicit purge list:
#  - OpenSubtitles I<->l OCR artifacts
#  - SRT/HTML/URL garbage
#  - Closed-caption stage directions
#  - Profanity spam & slurs
#  - Apostrophe-stripped contraction typos
#  - Subtitle vocalized filler noise
#  - 1934 Webster's 3-letter archaic junk & run-on typos
PURGE = {
    # I <-> l OCR artifacts
    "ls", "lf", "ln", "lt", "ll", "ii", "iike", "aii", "iove", "iife", "iook",
    "iong", "iast", "iittle", "iive", "iearn", "ieast", "iaw", "iady", "iand",
    "iarge", "iaugh", "ieave", "iead", "iine", "iight", "iist", "iost", "iater",
    "lsn", "lnto", "ltaly", "lnstead", "wiil", "wili", "teii", "caii", "feii",
    "heii", "seii", "weii", "stiii", "kiil", "fuii", "puii", "smiie", "tiil", "untii",
    # SRT/HTML/encoding/fragment garbage
    "chffffff", "quot", "amp", "gt", "nbsp", "re", "ve", "ofthe", "inthe", "tothe",
    "http", "www", "com", "subtitles", "subtitle", "captions", "captioning",
    # Closed-caption stage directions
    "sighs", "sighing", "chuckles", "chuckling", "grunts", "grunting",
    "gasps", "gasping", "groans", "groaning", "sniffles", "sniffling",
    "blaring", "panting", "chattering", "bleep", "bleeps", "beeping",
    "indistinct", "mumbling", "scoffing", "cackling", "snickering",
    "guffawing", "whimpers", "whimpering",
    # Profanity spam & slurs
    "fuck", "fucked", "fucking", "fucker", "fuckers", "motherfucker", "motherfucking",
    "shit", "shitty", "shitting", "shits", "bullshit", "asshole", "assholes",
    "bitch", "bitches", "bitching", "cunt", "cunts", "whore", "whores",
    "slut", "sluts", "bastard", "bastards", "goddamn", "dammit", "crap", "crappy",
    "piss", "pissed", "pissing", "cock", "cocks", "cocksucker", "wanker", "twat",
    "douche", "douchebag", "dickhead", "nigger", "nigga", "faggot", "fag",
    "retard", "retarded", "wog", "wop", "kike", "spic", "chink", "ass", "pee", "tit",
    # Apostrophe-stripped contraction errors (proper contractions with ' are kept instead)
    "dont", "didnt", "im", "ive", "youre", "cant", "thats", "whats", "doesnt",
    "isnt", "wasnt", "werent", "arent", "wont", "wouldnt", "couldnt", "shouldnt",
    "havent", "hasnt", "hadnt", "theyre", "hes", "shes", "heres", "theres",
    "whos", "wheres", "lets", "youd", "someones",
    # Subtitle vocalized filler noise
    "erm", "hmm", "ooh", "mmm", "aah", "shh", "ohh", "heh", "ahh", "uhh", "umm",
    "aww", "hoo", "soo", "doo", "hee", "agh", "argh", "grr", "tch", "pst", "pos",
    "wha", "hunh",
    # Run-on typos & 1934 Webster's 3-letter archaic junk
    "iwas", "aswell", "begining", "nevers", "alway",
    "els", "ers", "ons", "ast", "bac", "dob", "soc", "cis", "gib", "ide", "ido",
    "ino", "imi", "ona", "aba", "oto", "bis", "ped", "rab", "vag", "rel", "ler",
    "gol", "loy", "ple", "poi", "sus", "ula", "rok", "yas", "lek", "wid", "fra",
    "rus", "tol", "lif", "obi", "yor", "zat", "pud", "aff", "qua", "vis", "tun",
    "twa", "gie", "toa", "ump", "ife", "ita", "udo", "ess", "kyu", "kui", "gam",
    "yat", "awa", "goy", "duk", "hic", "wou", "kon", "nob", "ree",
    "bap", "soe", "bab", "fop", "tye", "mya", "mim", "goi", "mab", "nid", "suu",
    "ume", "fet", "ods", "ern", "hie", "jef", "nou", "kor", "rhe", "ata", "hin",
    "neb", "nez", "nol", "tua", "bes", "ssi", "ber", "bur", "gor", "gra", "pho",
}

# Genuine everyday / irregular / British / modern tech / place words missing from 1934 Webster's 2nd Edition
EXTRA_WORDS = {
    # Irregulars, everyday words & common compounds missing from web2
    "okay", "mom", "moms", "mama", "bro", "women", "gentlemen", "policemen",
    "firemen", "businessmen", "spokesmen", "anymore", "anytime", "goodbye",
    "goodnight", "meantime", "girlfriend", "girlfriends", "boyfriend", "boyfriends",
    "became", "began", "blew", "woken", "gonna", "wanna", "gotta", "kinda",
    "outta", "dunno", "gimme", "oops", "yup", "yay", "hooray", "fella", "fellas",
    "aunty", "kiddo", "nerd", "nerds", "sarge", "meds", "info", "mini", "rehab",
    "disco", "mafia", "beep", "beeps", "makeup", "paperwork",
    "fridge", "fridges", "cookie", "cookies", "prom", "backyard", "briefcase",
    "wheelchair", "wheelchairs", "backpack", "backpacks", "hometown", "orphanage",
    "lifestyle", "lifestyles", "pasta", "sushi", "pizza", "pizzas", "taco", "tacos",
    "burrito", "burritos", "espresso", "latte", "cappuccino", "smoothie", "smoothies",
    "brownie", "brownies", "cupcake", "cupcakes", "pancake", "pancakes", "waffle",
    "waffles", "donut", "donuts", "doughnut", "doughnuts", "bagel", "bagels",
    "croissant", "croissants", "avocado", "avocados", "broccoli", "zucchini",
    "cilantro", "hummus", "tofu", "ramen", "noodle", "noodles", "salsa", "guacamole",
    "ketchup", "mayo", "veggie", "veggies", "snack", "snacks", "brunch", "takeout",
    "workout", "workouts", "cardio", "yoga", "pilates", "jogging", "biking",
    "hiking", "kayaking", "surfing", "skateboarding", "snowboarding", "skiing",
    "ironic", "coordinates", "cooperation", "programme", "programmes",
    "neighbourhood", "neighbourhoods", "offence", "offences", "marvellous",
    "defence", "licence", "practise", "travelling", "travelled", "cancelled",
    "cancelling", "labelled", "modelling", "jewellery", "tyre", "tyres", "cheque",
    "cheques", "aeroplane", "pyjamas", "yogurt",
    # Modern tech, computing, productivity & everyday acronyms
    "wifi", "iphone", "iphones", "ipad", "ipads", "macbook", "imac", "airpods",
    "ios", "macos", "android", "google", "gmail", "youtube", "zoom", "slack",
    "github", "chatgpt", "openai", "gemini", "claude", "netflix", "spotify",
    "uber", "lyft", "venmo", "paypal", "instagram", "facebook", "twitter",
    "tiktok", "reddit", "linkedin", "whatsapp", "snapchat", "discord", "twitch",
    "wikipedia", "internet", "online", "offline", "email", "emails", "emailed",
    "emailing", "website", "websites", "webpage", "laptop", "laptops", "desktop",
    "desktops", "smartphone", "smartphones", "cellphone", "cellphones", "app",
    "apps", "blog", "blogs", "blogger", "podcast", "podcasts", "selfie", "selfies",
    "emoji", "emojis", "meme", "memes", "hashtag", "vlog", "vlogs", "livestream",
    "streaming", "streamed", "download", "downloads", "downloaded", "downloading",
    "upload", "uploads", "uploaded", "uploading", "login", "logout", "signup",
    "username", "usernames", "passcode", "cyber", "crypto", "bitcoin", "blockchain",
    "database", "databases", "software", "hardware", "firmware", "malware",
    "ransomware", "phishing", "firewall", "router", "routers", "modem", "bluetooth",
    "ethernet", "usb", "hdmi", "ssd", "cpu", "gpu", "ram", "led", "oled", "lcd",
    "gps", "dvd", "dvds", "mp3", "pdf", "jpg", "png", "gif", "html", "css", "json",
    "xml", "sql", "api", "apis", "sdk", "cli", "gui", "url", "urls", "vpn", "dns",
    "iot", "ceo", "cfo", "cto", "coo", "diy", "faq", "fyi", "asap", "tbd", "eta",
    "rsvp", "atm", "vip", "dna", "rna", "fbi", "cia", "nsa", "nasa", "fda", "cdc",
    "epa", "irs", "dmv", "tsa", "usa", "nyc", "covid", "telehealth", "webcam",
    "headset", "earbuds", "charger", "powerbank", "trackpad", "touchscreen",
    "screenshot", "screenshots", "voicemail", "texting", "texted", "inbox",
    "outbox", "spam", "backup", "backups", "sync", "synced", "syncing", "reboot",
    "rebooted", "upgrade", "upgrades", "upgraded", "uninstall", "plugin", "plugins",
    "widget", "widgets", "browser", "browsers", "bookmark", "bookmarks", "pixel",
    "pixels", "megapixel", "gigabyte", "terabyte", "bandwidth", "hotspot",
    "broadband", "telecom", "startup", "startups", "freelance", "freelancer",
    "coworking", "onboarding", "workflow", "workflows", "dashboard", "dashboards",
    "analytics", "spreadsheet", "spreadsheets", "slideshow", "checklist",
    "checklists", "todo", "todos", "brainstorm", "brainstorming", "standup",
    "backlog", "debug", "debugging", "deploy", "deployed", "deploying",
    "deployment", "repo", "javascript", "typescript", "linux", "docker",
    "kubernetes", "serverless", "microservice", "dataset", "datasets", "pentop",
    # Major world countries, regions, states & cities
    "london", "paris", "tokyo", "africa", "asia", "australia", "america", "canada",
    "mexico", "brazil", "india", "china", "japan", "korea", "spain", "italy",
    "russia", "ireland", "switzerland", "sweden", "norway", "denmark", "poland",
    "greece", "turkey", "egypt", "israel", "vietnam", "thailand", "pakistan",
    "afghanistan", "ukraine", "chicago", "boston", "seattle", "miami", "dallas",
    "houston", "atlanta", "denver", "detroit", "philadelphia", "brooklyn",
    "manhattan", "hollywood", "california", "texas", "florida", "hawaii", "alaska",
    "sydney", "toronto", "berlin", "madrid", "rome", "moscow", "seoul", "beijing",
    "shanghai", "mumbai", "dubai", "singapore", "hong", "kong",
}

# ── Shared zero-leakage & prose corpus helpers ──────────────────────────────

_RE_WIKI_HYPHEN = re.compile(r"\s*@-@\s*")
_RE_WIKI_COMMA = re.compile(r"\s*@,@\s*")
_RE_WIKI_DOT = re.compile(r"\s*@\.@\s*")
_RE_SPACED_CONTR = re.compile(r"\b([a-z]+)\s+'(s|t|m|re|ve|ll|d)\b")
_RE_SPACED_NT = re.compile(r"\b([a-z]+)\s+n't\b")
_RE_NON_VOCAB = re.compile(r"[^a-z0-9']+")
_RE_SENT_SPLIT = re.compile(r"[.!?;\r\n]+")


def norm_prose_line(s: str) -> str:
    """Fast regex-accelerated normalization matching model.normalize_target_text + edge-apostrophe stripping."""
    if "&" in s:
        s = html.unescape(s)
    s = s.lower()
    if "’" in s:
        s = s.replace("’", "'")
    if "‘" in s:
        s = s.replace("‘", "'")
    if "`" in s:
        s = s.replace("`", "'")
    if "'" in s:
        s = _RE_SPACED_NT.sub(r"\1n't", s)
        s = _RE_SPACED_CONTR.sub(r"\1'\2", s)
    s = _RE_NON_VOCAB.sub(" ", s).strip()
    if "'" not in s:
        return s
    toks = [w.strip("'") for w in s.split()]
    return " ".join(w for w in toks if w)


def word_runs(s: str, n: int = 4) -> set[str]:
    w = s.split()
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)} if len(w) >= n else set()


def _is_excluded_toks(line: str, toks: list[str], ex_full: set[str], ex_4tuples: set[tuple[str, str, str, str]]) -> bool:
    if line in ex_full:
        return True
    n = len(toks)
    if n >= 4 and ex_4tuples:
        for i in range(n - 3):
            if (toks[i], toks[i + 1], toks[i + 2], toks[i + 3]) in ex_4tuples:
                return True
    return False


def extract_app_practice_prompts() -> list[str]:
    """Read PERSONAL_FT_PROMPTS from js/app.js so PenTop's practice/eval deck is strictly excluded."""
    app_js = ROOT / "js" / "app.js"
    if not app_js.exists():
        return []
    src = app_js.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"const\s+PERSONAL_FT_PROMPTS\s*=\s*\[(.*?)\];", src, re.DOTALL)
    if not m:
        return []
    prompts = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        qm = re.match(r"""^(['"])(.*?)\1\s*,?$""", line)
        if qm:
            prompts.append(qm.group(2))
    return prompts


def load_excluded_sets() -> tuple[set[str], set[str], dict[str, int]]:
    """Load ALL held-out eval/dev/test/practice strings (never allowed in lexicon, char LM, or word LM)."""
    import torch

    counts: dict[str, int] = {}
    raw_lines: list[str] = []

    v2_path = DATA / "v2_dataset.pt"
    if v2_path.exists():
        v2 = torch.load(v2_path, weights_only=False)
        vp = [norm_prose_line(t) for _, t, _ in v2.get("val_phrases", [])]
        counts["v2_val_phrases"] = len(vp)
        raw_lines.extend(vp)

    pp_path = DATA / "penpal_prepared.pt"
    if pp_path.exists():
        pp = torch.load(pp_path, weights_only=False)
        pv = [norm_prose_line(t) for _, t, _ in pp.get("val", [])]
        counts["penpal_val"] = len(pv)
        raw_lines.extend(pv)

    ft_prompts = [norm_prose_line(p) for p in extract_app_practice_prompts()]
    counts["personal_ft_prompts"] = len(ft_prompts)
    raw_lines.extend(ft_prompts)

    ex_full = {x for x in raw_lines if x}
    ex_runs: set[str] = set()
    for x in ex_full:
        ex_runs.update(word_runs(x, 4))
    return ex_full, ex_runs, counts


def is_excluded_line(line: str, ex_full: set[str], ex_runs: set[str]) -> bool:
    if not line or line in ex_full:
        return True
    if ex_runs and (word_runs(line, 4) & ex_runs):
        return True
    return False


def _detokenize_wikitext(text: str) -> str:
    text = _RE_WIKI_HYPHEN.sub(" ", text)
    text = _RE_WIKI_COMMA.sub("", text)
    text = _RE_WIKI_DOT.sub(" ", text)
    return text


def iter_clean_prose_corpora(ex_full: set[str], ex_runs: set[str], include_wikitext: bool = True):
    """
    Yield `(source_name, license_str, domain_weight, list_of_clean_lines, stats_dict)`
    for every available leak-free written-English prose corpus.

    Caches the leak-free normalized lines in git-ignored `ml/data/lm_corpora/clean_prose_cache.pkl`
    keyed by the SHA-256 of the exclusion sets so downstream scripts (`build_wordlm.py`, `build_lm.py`)
    load in ~1s instead of re-normalizing 48M tokens.
    """
    import hashlib
    import pickle
    import nltk
    import torch

    h = hashlib.sha256()
    h.update(f"wt={int(include_wikitext)}|v2|".encode())
    for x in sorted(ex_full):
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    ex_sig = h.hexdigest()[:16]
    cache_path = CORPORA_DIR / f"clean_prose_cache_{ex_sig}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as f:
            cached = pickle.load(f)
        for item in cached:
            yield item
        return

    if NLTK_DATA_DIR.exists():
        nltk.data.path.insert(0, str(NLTK_DATA_DIR))

    ex_4tuples = {tuple(r.split()) for r in ex_runs}

    def _filter_sentences(raw_iter):
        kept = []
        n_excl = 0
        n_toks = 0
        for raw in raw_iter:
            ln = norm_prose_line(raw)
            if not ln:
                continue
            toks = ln.split()
            if not toks:
                continue
            if _is_excluded_toks(ln, toks, ex_full, ex_4tuples):
                n_excl += 1
                continue
            kept.append(ln)
            n_toks += len(toks)
        return kept, {"lines": len(kept), "tokens": n_toks, "excluded": n_excl}

    results = []

    # 1. PenPal train split (MIT) — everyday modern English sentences
    pp_path = DATA / "penpal_prepared.pt"
    if pp_path.exists():
        pp_train = [t for _, t, _ in torch.load(pp_path, weights_only=False).get("train", [])]
        lines, st = _filter_sentences(pp_train)
        results.append(("penpal_train", "MIT", 6, lines, st))

    # 2. NLTK Brown Corpus (balanced 15-genre American English prose)
    if NLTK_DATA_DIR.exists():
        from nltk.corpus import abc, brown, gutenberg, inaugural, reuters, state_union, webtext

        brown_raw = (" ".join(s) for s in brown.sents())
        lines, st = _filter_sentences(brown_raw)
        results.append(("nltk_brown", "Academic/Non-commercial (Brown University)", 3, lines, st))

        def _raw_sents(corpus):
            for fid in corpus.fileids():
                txt = corpus.raw(fid)
                for chunk in _RE_SENT_SPLIT.split(txt):
                    if chunk.strip():
                        yield chunk

        for name, corpus, lic, w in (
            ("nltk_gutenberg", gutenberg, "Public Domain (Project Gutenberg)", 3),
            ("nltk_abc", abc, "NLTK / ABC News 2006", 3),
            ("nltk_reuters", reuters, "Academic/Non-commercial (Reuters-21578)", 2),
            ("nltk_webtext", webtext, "NLTK WebText (conversational)", 6),
            ("nltk_inaugural", inaugural, "Public Domain (US Inaugural Addresses)", 2),
            ("nltk_state_union", state_union, "Public Domain (US State of the Union)", 2),
        ):
            lines, st = _filter_sentences(_raw_sents(corpus))
            results.append((name, lic, w, lines, st))

    # 3. WikiText-103 raw shard 0 train (CC BY-SA 3.0) — ~42M tokens of modern encyclopedic prose
    if include_wikitext and WIKITEXT_PARQUET.exists():
        import pyarrow.parquet as pq

        tbl = pq.read_table(WIKITEXT_PARQUET, columns=["text"])
        col = tbl["text"].to_pylist()

        def _wiki_sents():
            for para in col:
                if not para:
                    continue
                s = para.strip()
                if not s or s.startswith("="):
                    continue
                s = _detokenize_wikitext(s)
                for chunk in _RE_SENT_SPLIT.split(s):
                    if chunk.strip():
                        yield chunk

        lines, st = _filter_sentences(_wiki_sents())
        results.append(("wikitext103_train_0", "CC BY-SA 3.0 (Salesforce/WikiText-103-raw)", 1, lines, st))

    CORPORA_DIR.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    for item in results:
        yield item


# ── Dictionary & morphology validation ──────────────────────────────────────

def _load_dict_stems() -> set[str]:
    """Load lowercased alphabetic stems (len >= 3) from macOS /usr/share/dict."""
    stems: set[str] = set()
    words_path = DICT_DIR / "words"
    if not words_path.exists():
        raise FileNotFoundError(f"System dictionary not found at {words_path}")
    for ln in words_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        w = ln.strip().lower()
        if len(w) >= 3 and w.isalpha():
            stems.add(w)
    web2a_path = DICT_DIR / "web2a"
    if web2a_path.exists():
        for ln in web2a_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            for tok in re.findall(r"[a-z]+", ln.lower()):
                if len(tok) >= 3:
                    stems.add(tok)
    conn_path = DICT_DIR / "connectives"
    if conn_path.exists():
        for ln in conn_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            w = ln.strip().lower()
            if len(w) >= 3 and w.isalpha():
                stems.add(w)
    stems -= PURGE
    return stems


def _is_valid_inflection(w: str, stems: set[str], depth: int = 0) -> bool:
    """True if `w` (len >= 3, pure [a-z]+) is a dictionary stem or a regular English inflection/derivation."""
    if w in stems:
        return True
    if depth > 1:
        return False

    for br, us in (
        ("our", "or"), ("ours", "ors"), ("oured", "ored"), ("ouring", "oring"),
        ("ourite", "orite"), ("ourites", "orites"),
        ("ise", "ize"), ("ised", "ized"), ("ises", "izes"), ("ising", "izing"),
        ("isation", "ization"), ("tre", "ter"), ("tres", "ters"),
    ):
        if w.endswith(br) and len(w) > len(br) + 2:
            if _is_valid_inflection(w[:-len(br)] + us, stems, depth + 1):
                return True

    if w.endswith("ies") and len(w) > 4 and (w[:-3] + "y") in stems:
        return True
    if w.endswith("ves") and len(w) > 4 and ((w[:-3] + "f") in stems or (w[:-3] + "fe") in stems):
        return True
    if w.endswith("es") and len(w) > 4 and w[:-2] in stems:
        return True
    if w.endswith("s") and len(w) > 3 and w[:-1] in stems:
        return True

    if w.endswith("ied") and len(w) > 4 and (w[:-3] + "y") in stems:
        return True
    if w.endswith("ed") and len(w) > 4:
        b = w[:-2]
        if b in stems or (b + "e") in stems:
            return True
        if len(b) >= 4 and b[-1] == b[-2] and b[:-1] in stems:
            return True
    if w.endswith("d") and len(w) > 3 and w[-2] == "e" and w[:-1] in stems:
        return True

    if w.endswith("ing") and len(w) > 4:
        b = w[:-3]
        if b in stems or (b + "e") in stems:
            return True
        if len(b) >= 3 and b[-1] == b[-2] and b[:-1] in stems:
            return True
        if b.endswith("y") and (b[:-1] + "ie") in stems:
            return True

    for suf in ("er", "est"):
        if w.endswith("i" + suf) and len(w) > len(suf) + 3 and (w[:-len(suf) - 1] + "y") in stems:
            return True
        if w.endswith(suf) and len(w) > len(suf) + 2:
            b = w[:-len(suf)]
            if b in stems or (b + "e") in stems:
                return True
            if len(b) >= 3 and b[-1] == b[-2] and b[:-1] in stems:
                return True

    if w.endswith("ily") and len(w) > 4 and (w[:-3] + "y") in stems:
        return True
    if w.endswith("ly") and len(w) > 4:
        b = w[:-2]
        if b in stems or (b + "e") in stems or (b + "le") in stems:
            return True
    if w.endswith("ally") and len(w) > 6 and w[:-2] in stems:
        return True

    for suf in ("ings", "ers", "ors"):
        if w.endswith(suf) and len(w) > len(suf) + 2 and _is_valid_inflection(w[:-1], stems, depth + 1):
            return True
    for suf in ("ness", "less"):
        if w.endswith(suf) and len(w) > 6 and (w[:-4] in stems or (w[:-4].endswith("i") and w[:-5] + "y" in stems)):
            return True
    if w.endswith("ful") and len(w) > 5 and (w[:-3] in stems or (w[:-3].endswith("i") and w[:-4] + "y" in stems)):
        return True
    if w.endswith("able") and len(w) > 6 and (w[:-4] in stems or (w[:-4] + "e") in stems):
        return True
    for suf in ("ment", "ments", "ize", "ized", "izing", "izes"):
        if w.endswith(suf) and len(w) > len(suf) + 3:
            b = w[:-len(suf)]
            if b in stems or (b + "e") in stems:
                return True

    for pre in ("un", "re", "non", "pre", "over", "under", "out", "mis", "dis", "sub", "super", "anti"):
        if w.startswith(pre) and len(w) >= len(pre) + 4 and _is_valid_inflection(w[len(pre):], stems, depth + 1):
            return True

    return False


def _load_scrubbed_subtitles(freq_path: Path) -> dict[str, int]:
    raw: dict[str, int] = {}
    for ln in Path(freq_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        p = ln.split()
        if len(p) == 2 and p[1].isdigit():
            c = int(p[1])
            if c > 0:
                raw.setdefault(p[0].lower(), c)

    sub: dict[str, int] = {}
    for w, c in raw.items():
        if not re.fullmatch(r"[a-z]+", w):
            continue
        if w in PURGE or w in NT:
            continue
        if re.search(r"([a-z])\1\1", w):
            continue
        sub[w] = c

    # Reconstruct English contractions from split OpenSubtitles tokens ("don 't" -> "don't", etc.)
    used = 0
    for stem, contr in NT.items():
        cnt = raw.get(stem, 0)
        if cnt > 0:
            sub[contr] = cnt
            used += cnt
        sub.pop(stem, None)
    if "won" in raw:
        sub["won't"] = int(raw["won"] * 0.88)
        sub["won"] = max(1, raw["won"] - sub["won't"])
    if "'t" in raw and "can" in raw:
        sub["can't"] = max(1, raw["'t"] - used - sub.get("won't", 0))
        sub["can"] = max(1, raw["can"] - sub["can't"])
    for end, shares in ENDINGS.items():
        base_cnt = raw.get(end, 0)
        for contr, share in shares.items():
            cnt = int(base_cnt * share)
            if cnt > 0:
                sub[contr] = cnt

    for w, default_cnt in EXTRA_CONTRACTIONS.items():
        sub.setdefault(w, default_cnt)
    return sub


def _is_valid_contraction(w: str, valid_contractions: set[str], stems: set[str]) -> bool:
    if w in valid_contractions:
        return True
    # Allow genuine prose possessives/contractions like "city's", "world's" ONLY if stem is valid
    if w.endswith("'s") and len(w) >= 4:
        base = w[:-2]
        if base.isalpha() and base not in PURGE and (base in stems or base in EXTRA_WORDS):
            return True
    return False


def load_clean_lexicon(
    freq_path: Path = FREQ_IN,
    max_words: int = 30000,
    prose_weight: float = 0.78,
    verbose: bool = True,
) -> dict[str, float]:
    """
    Return {word: blended_weight} for the top `max_words` (~30,000) clean English words,
    blending leak-free written prose unigrams (`prose_weight`) with scrubbed OpenSubtitles
    unigrams (`1 - prose_weight`). Pure digits are excluded (handled by `<NUM>` state).
    """
    ex_full, ex_runs, ex_counts = load_excluded_sets()
    if verbose:
        print(f"Exclusion sets loaded: {ex_counts} (unique lines={len(ex_full):,}, 4-word runs={len(ex_runs):,})")

    prose_weighted = collections.Counter()
    prose_raw = collections.Counter()
    source_stats = []
    for name, lic, weight, lines, st in iter_clean_prose_corpora(ex_full, ex_runs):
        source_stats.append((name, lic, weight, st))
        for ln in lines:
            for tok in ln.split():
                if tok.isdigit():
                    continue
                prose_raw[tok] += 1
                prose_weighted[tok] += weight

    if verbose:
        print("\nProse corpus stats (strictly leak-free):")
        for name, lic, w, st in source_stats:
            print(f"  {name:20s} w={w} | lines={st['lines']:8,d} | tokens={st['tokens']:10,d} | excl={st['excluded']:4d} | {lic}")

    sub_counts = _load_scrubbed_subtitles(freq_path)
    stems = _load_dict_stems()

    valid_contractions = set(NT.values()) | {"can't", "won't"} | set(EXTRA_CONTRACTIONS.keys())
    for shares in ENDINGS.values():
        valid_contractions.update(shares.keys())

    # Candidate universe: words from prose, scrubbed subtitles, valid contractions, and curated extras
    candidates = set(prose_raw.keys()) | set(sub_counts.keys()) | valid_contractions | EXTRA_WORDS
    valid_words: set[str] = set()

    for w in candidates:
        if not w or w in PURGE or w.isdigit():
            continue
        if not re.fullmatch(r"[a-z0-9']+", w):
            continue
        if w.startswith("'") or w.endswith("'") or "''" in w:
            continue
        if re.search(r"([a-z])\1\1", w):
            continue

        if "'" in w:
            if _is_valid_contraction(w, valid_contractions, stems):
                # Require either curated contraction or strong prose evidence (>= 25 raw hits)
                if w in valid_contractions or prose_raw[w] >= 25:
                    valid_words.add(w)
            continue

        if not w.isalpha():
            # Allow curated alphanumeric tech tokens like "mp3" only
            if w in EXTRA_WORDS:
                valid_words.add(w)
            continue

        L = len(w)
        if L == 1:
            if w in VALID_1:
                valid_words.add(w)
        elif L == 2:
            if w in VALID_2:
                valid_words.add(w)
        elif L == 3:
            # Strict 3-letter gate: curated modern English whitelist ONLY (kills 1934 Webster's & foreign 3-letter junk)
            if w in MODERN_3_WHITELIST:
                valid_words.add(w)
        else:
            if w in EXTRA_WORDS:
                valid_words.add(w)
            elif _is_valid_inflection(w, stems):
                # Require clean prose attestation (>= 3 raw occurrences) OR strong subtitle frequency (>= 150)
                if prose_raw[w] >= 3 or (sub_counts.get(w, 0) >= 150 and w not in PROSE_ONLY_FREQ):
                    valid_words.add(w)

    # Normalize prose & subtitle distributions over valid_words and blend
    tot_prose = float(sum(prose_weighted[w] for w in valid_words)) or 1.0
    tot_sub = float(sum(sub_counts.get(w, 0) for w in valid_words if w not in PROSE_ONLY_FREQ)) or 1.0
    sub_weight = 1.0 - prose_weight

    # Gentle prior floor (~rank 26,000) so modern everyday/tech words stay in the 30k lexicon
    extra_floor_p = 3.5e-6

    blended: dict[str, float] = {}
    for w in valid_words:
        p_pr = prose_weighted[w] / tot_prose
        if w in PROSE_ONLY_FREQ:
            # Never let OpenSubtitles closed captions inflate stage-direction words
            if prose_raw[w] < 20:
                continue
            p = p_pr
        else:
            p_su = sub_counts.get(w, 0) / tot_sub
            p = prose_weight * p_pr + sub_weight * p_su
            if w in EXTRA_WORDS or w in valid_contractions:
                p = max(p, extra_floor_p)
        if p > 0.0:
            blended[w] = p

    # Keep top `max_words` (30,000), always preserving curated contractions + VALID_1 + VALID_2
    must_keep = (VALID_1 | VALID_2 | valid_contractions) & set(blended.keys())
    ranked = sorted(blended, key=lambda w: (-blended[w], w))
    chosen = list(ranked[:max_words])
    chosen_set = set(chosen)
    missing_must = [w for w in sorted(must_keep) if w not in chosen_set]
    if missing_must:
        # Swap out lowest-ranked non-must-keep entries so final count stays <= max_words
        drop_n = len(missing_must)
        kept_tail = [w for w in chosen if w not in must_keep]
        to_drop = set(kept_tail[-drop_n:])
        chosen = [w for w in chosen if w not in to_drop] + missing_must

    out = {w: blended[w] for w in chosen}
    return out


def write_lexicon(out_path: Path = LEX_OUT, freq_path: Path = FREQ_IN, max_words: int = 30000) -> dict:
    clean = load_clean_lexicon(freq_path, max_words=max_words, verbose=True)
    total = sum(clean.values())
    words = sorted(clean, key=lambda w: (-clean[w], w))
    payload = {
        "count": len(words),
        "words": words,
        "logp100": [int(round(math.log(clean[w] / total) * 100)) for w in words],
    }
    out_path = Path(out_path)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def main():
    payload = write_lexicon(LEX_OUT, FREQ_IN, max_words=30000)
    print(f"\nWrote {payload['count']:,} words to {LEX_OUT} ({LEX_OUT.stat().st_size / 1024:.1f} KB)")
    print("Top 30 words:", payload["words"][:30])
    wset = set(payload["words"])
    for probe in ("the", "i'm", "don't", "coffee", "laptop", "phone", "music", "laughs", "pentop", "sighs", "subtitles", "iwas", "aba", "oto", "fuck"):
        rank = payload["words"].index(probe) + 1 if probe in wset else -1
        print(f"  probe {probe:12s}: rank={rank}")


if __name__ == "__main__":
    main()
