#!/usr/bin/env python3
"""
Build a clean English word-frequency lexicon for CTC prefix beam search in both Python and browser JS.

Filters OpenSubtitles frequency data (ml/data/en_50k.txt) against the macOS system dictionary
(/usr/share/dict/words + web2a + connectives) plus valid inflections/plurals, reconstructed English
contractions, common valid short words, digits, and modern tech/everyday words — while purging
OpenSubtitles OCR typos (ls, lf, ln, iike, aii, chffffff, >=3 repeated letters, 2-letter non-words).

Output: ../models/lexicon-50k.json
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREQ_IN = ROOT / "ml" / "data" / "en_50k.txt"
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

# Explicit purge list: OpenSubtitles OCR typos (I<->l confusion), SRT/HTML tags, apostrophe-stripped typos, fillers
PURGE = {
    # I <-> l OCR artifacts
    "ls", "lf", "ln", "lt", "ll", "ii", "iike", "aii", "iove", "iife", "iook",
    "iong", "iast", "iittle", "iive", "iearn", "ieast", "iaw", "iady", "iand",
    "iarge", "iaugh", "ieave", "iead", "iine", "iight", "iist", "iost", "iater",
    "lsn", "lnto", "ltaly", "lnstead", "wiil", "wili", "teii", "caii", "feii",
    "heii", "seii", "weii", "stiii", "kiil", "fuii", "puii", "smiie", "tiil", "untii",
    # SRT/HTML/encoding/fragment garbage
    "chffffff", "quot", "amp", "gt", "nbsp", "re", "ve", "ofthe", "inthe", "tothe",
    "http", "www", "com",
    # Apostrophe-stripped contraction errors (proper contractions with ' are kept instead)
    "dont", "didnt", "im", "ive", "youre", "cant", "thats", "whats", "doesnt",
    "isnt", "wasnt", "werent", "arent", "wont", "wouldnt", "couldnt", "shouldnt",
    "havent", "hasnt", "hadnt", "theyre", "hes", "shes", "heres", "theres",
    "whos", "wheres", "lets",
    # Subtitle vocalized filler noise
    "erm", "hmm", "ooh", "mmm", "aah", "shh", "ohh", "heh", "ahh", "uhh", "umm",
    "aww", "hoo", "soo", "doo", "hee", "agh", "argh", "grr", "tch", "pst", "pos",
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
    "disco", "mafia", "beep", "beeps", "beeping", "bleep", "makeup", "paperwork",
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
    "cheques", "aeroplane", "pyjamas", "yogurt", "crappy", "crap", "fart",
    "fuck", "fucked", "fucking", "fucker", "shit", "shitty", "asshole", "assholes",
    "bullshit", "goddamn", "dammit",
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

# Common digits & everyday numbers (vocab includes 0-9)
DIGITS_AND_NUMBERS = {
    **{str(d): 5000 for d in range(10)},
    **{str(n): 2500 for n in (
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 30, 35, 40, 45,
        50, 60, 70, 75, 80, 90, 100, 200, 250, 300, 500, 1000,
        2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027, 2028, 2029,
    )},
}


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
    # Include base words that Webster's 2nd Edition only lists inside web2a compounds (e.g., hang, box, proud, heard)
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

    # British spelling variants -> US stem check
    for br, us in (
        ("our", "or"), ("ours", "ors"), ("oured", "ored"), ("ouring", "oring"),
        ("ourite", "orite"), ("ourites", "orites"),
        ("ise", "ize"), ("ised", "ized"), ("ises", "izes"), ("ising", "izing"),
        ("isation", "ization"), ("tre", "ter"), ("tres", "ters"),
    ):
        if w.endswith(br) and len(w) > len(br) + 2:
            if _is_valid_inflection(w[:-len(br)] + us, stems, depth + 1):
                return True

    # Plurals & 3rd-person singular: -s, -es, -ies, -ves
    if w.endswith("ies") and len(w) > 4 and (w[:-3] + "y") in stems:
        return True
    if w.endswith("ves") and len(w) > 4 and ((w[:-3] + "f") in stems or (w[:-3] + "fe") in stems):
        return True
    if w.endswith("es") and len(w) > 4 and w[:-2] in stems:
        return True
    if w.endswith("s") and len(w) > 3 and w[:-1] in stems:
        return True

    # Past tense / participle: -ed, -ied, -d, doubled final consonant + ed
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

    # Gerund / present participle: -ing, e-drop + ing, doubled consonant + ing, -ying from -ie
    if w.endswith("ing") and len(w) > 4:
        b = w[:-3]
        if b in stems or (b + "e") in stems:
            return True
        if len(b) >= 3 and b[-1] == b[-2] and b[:-1] in stems:
            return True
        if b.endswith("y") and (b[:-1] + "ie") in stems:
            return True

    # Comparative / superlative / agent: -er, -est, -ier, -iest, doubled consonant
    for suf in ("er", "est"):
        if w.endswith("i" + suf) and len(w) > len(suf) + 3 and (w[:-len(suf) - 1] + "y") in stems:
            return True
        if w.endswith(suf) and len(w) > len(suf) + 2:
            b = w[:-len(suf)]
            if b in stems or (b + "e") in stems:
                return True
            if len(b) >= 3 and b[-1] == b[-2] and b[:-1] in stems:
                return True

    # Adverbs: -ly, -ily, -ally
    if w.endswith("ily") and len(w) > 4 and (w[:-3] + "y") in stems:
        return True
    if w.endswith("ly") and len(w) > 4:
        b = w[:-2]
        if b in stems or (b + "e") in stems or (b + "le") in stems:
            return True
    if w.endswith("ally") and len(w) > 6 and w[:-2] in stems:
        return True

    # Productive derivational suffixes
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

    # Common productive prefixes
    for pre in ("un", "re", "non", "pre", "over", "under", "out", "mis", "dis", "sub", "super", "anti"):
        if w.startswith(pre) and len(w) >= len(pre) + 4 and _is_valid_inflection(w[len(pre):], stems, depth + 1):
            return True

    return False


def load_clean_lexicon(freq_path: Path = FREQ_IN, max_words: int = 50000) -> dict[str, int]:
    """Return {word: count} filtered cleanly against the English dictionary + valid contractions/extras."""
    raw: dict[str, int] = {}
    for ln in Path(freq_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        p = ln.split()
        if len(p) == 2 and p[1].isdigit():
            c = int(p[1])
            if c > 0:
                raw.setdefault(p[0].lower(), c)

    stems = _load_dict_stems()
    keep: dict[str, int] = {}

    for w, c in raw.items():
        if not re.fullmatch(r"[a-z]+", w):
            continue
        if w in PURGE or w in NT:
            continue
        if re.search(r"([a-z])\1\1", w):
            continue
        if len(w) == 1:
            if w in VALID_1:
                keep[w] = c
        elif len(w) == 2:
            if w in VALID_2:
                keep[w] = c
        else:
            if w in EXTRA_WORDS or _is_valid_inflection(w, stems):
                keep[w] = c

    # Reconstruct English contractions from split OpenSubtitles tokens ("don 't" -> "don't", etc.)
    used = 0
    for stem, contr in NT.items():
        cnt = raw.get(stem, 0)
        if cnt > 0:
            keep[contr] = cnt
            used += cnt
        keep.pop(stem, None)
    if "won" in raw:
        keep["won't"] = int(raw["won"] * 0.88)
        keep["won"] = max(1, raw["won"] - keep["won't"])
    if "'t" in raw and "can" in raw:
        keep["can't"] = max(1, raw["'t"] - used - keep.get("won't", 0))
        keep["can"] = max(1, raw["can"] - keep["can't"])
    for end, shares in ENDINGS.items():
        base_cnt = raw.get(end, 0)
        for contr, share in shares.items():
            cnt = int(base_cnt * share)
            if cnt > 0:
                keep[contr] = cnt

    # Inject curated contractions, modern tech/everyday words, and digits not already present
    for w, default_cnt in EXTRA_CONTRACTIONS.items():
        keep.setdefault(w, default_cnt)
    for w in EXTRA_WORDS:
        if w not in PURGE and not re.search(r"([a-z])\1\1", w):
            keep.setdefault(w, raw.get(w, 2500))
    for w, default_cnt in DIGITS_AND_NUMBERS.items():
        keep.setdefault(w, default_cnt)

    # Final safety guard: vocabulary characters only, no purged tokens, no >=3 identical consecutive letters
    clean = {
        w: int(c)
        for w, c in keep.items()
        if c > 0
        and re.fullmatch(r"[a-z0-9']+", w)
        and w not in PURGE
        and not re.search(r"([a-z])\1\1", w)
        and (len(w) != 2 or w in VALID_2 or w.isdigit())
        and (len(w) != 1 or w in VALID_1 or w.isdigit())
    }

    if len(clean) > max_words:
        top = sorted(clean, key=lambda w: (-clean[w], w))[:max_words]
        clean = {w: clean[w] for w in top}
    return clean


def write_lexicon(out_path: Path = LEX_OUT, freq_path: Path = FREQ_IN) -> dict:
    clean = load_clean_lexicon(freq_path)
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
    payload = write_lexicon(LEX_OUT, FREQ_IN)
    print(f"Wrote {payload['count']} words to {LEX_OUT} ({LEX_OUT.stat().st_size / 1024:.1f} KB)")
    print("Top 25 words:", payload["words"][:25])


if __name__ == "__main__":
    main()
