import base64
import glob
import io
import math
import os
import re
import json
import time
import tempfile
import difflib
import unicodedata
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image
from scipy.stats import poisson

try:
    import pytesseract
except Exception:
    pytesseract = None

st.set_page_config(page_title="GG Predictor", page_icon="⚽", layout="centered")

# code: (competition name, results-file division, is_cup)
# Leagues listed here use the results files for ratings. Every other league that
# ESPN lists is found automatically and rated from each team's recent results.
ESPN_COMPS = {
    "eng.1": ("England - Premier League", "E0", False),
    "eng.2": ("England - Championship", "E1", False),
    "eng.3": ("England - League One", "E2", False),
    "eng.4": ("England - League Two", "E3", False),
    "eng.5": ("England - National League", "EC", False),
    "sco.1": ("Scotland - Premiership", "SC0", False),
    "sco.2": ("Scotland - Championship", "SC1", False),
    "ger.1": ("Germany - Bundesliga", "D1", False),
    "ger.2": ("Germany - 2. Bundesliga", "D2", False),
    "ita.1": ("Italy - Serie A", "I1", False),
    "ita.2": ("Italy - Serie B", "I2", False),
    "esp.1": ("Spain - La Liga", "SP1", False),
    "esp.2": ("Spain - Segunda", "SP2", False),
    "fra.1": ("France - Ligue 1", "F1", False),
    "fra.2": ("France - Ligue 2", "F2", False),
    "ned.1": ("Netherlands - Eredivisie", "N1", False),
    "bel.1": ("Belgium - Pro League", "B1", False),
    "por.1": ("Portugal - Primeira Liga", "P1", False),
    "tur.1": ("Turkey - Super Lig", "T1", False),
    "gre.1": ("Greece - Super League", "G1", False),
    "bra.1": ("Brazil - Serie A", "Brazil", False),
    "usa.1": ("USA - MLS", "USA", False),
    "swe.1": ("Sweden - Allsvenskan", "Sweden", False),
    "nor.1": ("Norway - Eliteserien", "Norway", False),
    "den.1": ("Denmark - Superliga", "Denmark", False),
    "sui.1": ("Switzerland - Super League", "Switzerland", False),
    "aut.1": ("Austria - Bundesliga", "Austria", False),
    "pol.1": ("Poland - Ekstraklasa", "Poland", False),
    "rou.1": ("Romania - Liga 1", "Romania", False),
    "rus.1": ("Russia - Premier League", "Russia", False),
    "fin.1": ("Finland - Veikkausliiga", "Finland", False),
    "irl.1": ("Ireland - Premier Division", "Ireland", False),
    "arg.1": ("Argentina - Liga", "Argentina", False),
    "mex.1": ("Mexico - Liga MX", "Mexico", False),
    "jpn.1": ("Japan - J1 League", "Japan", False),
    "chn.1": ("China - Super League", "China", False),
    "eng.fa": ("FA Cup", None, True),
    "eng.league_cup": ("League Cup", None, True),
    "esp.copa_del_rey": ("Copa del Rey", None, True),
    "ger.dfb_pokal": ("DFB-Pokal", None, True),
    "ita.coppa_italia": ("Coppa Italia", None, True),
    "fra.coupe_de_france": ("Coupe de France", None, True),
    "uefa.champions": ("Champions League", None, True),
    "uefa.europa": ("Europa League", None, True),
    "uefa.europa.conf": ("Conference League", None, True),
}
# Always scanned too, in case ESPN's league list leaves them out.
EXTRA_DIR_CODES = [
    "eng.w.1", "esp.w.1", "ger.w.1", "fra.w.1", "ita.w.1", "usa.w.1", "usa.nwsl",
    "uefa.w.champions", "ned.2", "ger.3", "por.2", "tur.2", "bel.2", "sco.3",
    "sui.1", "isr.1",
    "qat.1", "ksa.1", "uae.1", "idn.1", "phi.1", "ind.1", "aus.1", "kor.1",
    "egy.1", "rsa.1", "col.1", "chi.1", "uru.1", "per.1", "ecu.1", "par.1",
    "bol.1", "ven.1", "cro.1", "cze.1", "hun.1", "ukr.1", "ser.1",
    "bul.1", "svk.1", "slo.1", "nir.1", "wal.1", "isl.1", "cyp.1", "kaz.1",
    "tha.1", "mys.1", "sgp.1", "vnm.1", "hkg.1", "nzl.1", "crc.1", "gua.1",
    "hon.1", "pan.1", "jam.1", "mar.1", "tun.1", "alg.1", "nga.1", "gha.1",
    "ger.4", "esp.3", "ita.3", "fra.3", "eng.6",
]
HEADERS = {"User-Agent": "Mozilla/5.0"}
BUCKET = int(time.time() // 21600)   # team data: refreshed every 6 hours
RB = int(time.time() // 600)         # results: refreshed every 10 minutes
BASE_RATE = 1.35
BASE_BTTS = 0.52                     # share of matches where both teams score
HIST_PATH = os.path.join(tempfile.gettempdir(), "gg_history_v2.json")
SNAP_PATH = os.path.join(tempfile.gettempdir(), "gg_daily_snap.json")
MAR_PATH = os.path.join(tempfile.gettempdir(), "gg_marathon.json")
ONE_DAY = pd.Timedelta(days=1)
REAL = ["League files", "Live results"]


def _clean_secret(v):
    return str(v).strip().strip('"').strip("'").strip()


def _secret(name, default=""):
    """Read a Secret. Also accepts different capital letters and [tables]."""
    try:
        return _clean_secret(st.secrets[name])
    except Exception:
        pass
    try:
        want = name.lower()
        for k in st.secrets.keys():
            if str(k).strip().lower() == want:
                return _clean_secret(st.secrets[k])
            v = st.secrets[k]
            if hasattr(v, "keys"):
                for k2 in v.keys():
                    if str(k2).strip().lower() == want:
                        return _clean_secret(v[k2])
    except Exception:
        pass
    return default


def secret_names():
    try:
        return sorted(str(k) for k in st.secrets.keys())
    except Exception:
        return []


SDB_KEY = _secret("SPORTSDB_KEY", "3") or "3"
AF_KEY = _secret("APIFOOTBALL_KEY", "")
GH_TOKEN = _secret("GITHUB_TOKEN", "")
GH_REPO = _secret("GITHUB_REPO", "TWENTY2-22/gg2plus-predictor") or "TWENTY2-22/gg2plus-predictor"
GH_BRANCH = _secret("GITHUB_BRANCH", "data") or "data"
GH_ON = bool(GH_TOKEN)


# ---------------- GitHub backup (saved picks survive restarts) ----------------
@st.cache_resource
def _store():
    return {"sha": {}, "blocked": False, "branch_ok": False, "err": "", "last": ""}


def _why(code):
    return {
        401: "GitHub rejected the token (401). Check GITHUB_TOKEN in Secrets.",
        403: "The token has no write permission (403). Set Contents to Read and write.",
        404: "Repository not found, or the token has no access to it (404). "
             "Check GITHUB_REPO and the token's repository.",
        422: "GitHub refused the save (422).",
    }.get(code, f"GitHub error {code}.")


def _gh(method, path="", accept="application/vnd.github+json", **kw):
    url = f"https://api.github.com/repos/{GH_REPO}" + (f"/{path}" if path else "")
    headers = {"Authorization": f"Bearer {GH_TOKEN}", "Accept": accept,
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "gg-predictor"}
    return requests.request(method, url, headers=headers, timeout=20, **kw)


def gh_branch_ready():
    s = _store()
    if s["branch_ok"]:
        return True
    try:
        repo = _gh("GET")
        if repo.status_code != 200:
            s["err"] = _why(repo.status_code)
            return False
        r = _gh("GET", f"branches/{GH_BRANCH}")
        if r.status_code == 200:
            s["branch_ok"] = True
            return True
        if r.status_code == 404:
            base = repo.json().get("default_branch", "main")
            ref = _gh("GET", f"git/ref/heads/{base}")
            if ref.status_code != 200:
                s["err"] = _why(ref.status_code)
                return False
            sha = ref.json()["object"]["sha"]
            c = _gh("POST", "git/refs",
                    json={"ref": f"refs/heads/{GH_BRANCH}", "sha": sha})
            if c.status_code in (200, 201):
                s["branch_ok"] = True
                return True
            s["err"] = _why(c.status_code)
            return False
        s["err"] = _why(r.status_code)
    except Exception as e:
        s["err"] = f"Could not reach GitHub ({type(e).__name__})."
    return False


def gh_read(name):
    """Returns (object, sha, ok). ok is False if GitHub could not be read."""
    s = _store()
    try:
        r = _gh("GET", f"contents/data/{name}", params={"ref": GH_BRANCH})
        if r.status_code == 404:
            return None, None, True
        if r.status_code != 200:
            s["err"] = _why(r.status_code)
            return None, None, False
        d = r.json()
        sha = d.get("sha")
        if d.get("content"):
            raw = base64.b64decode(d["content"])
        else:
            r2 = _gh("GET", f"contents/data/{name}", params={"ref": GH_BRANCH},
                     accept="application/vnd.github.raw+json")
            if r2.status_code != 200:
                s["err"] = _why(r2.status_code)
                return None, sha, False
            raw = r2.content
        return json.loads(raw), sha, True
    except Exception as e:
        s["err"] = f"Could not read from GitHub ({type(e).__name__})."
        return None, None, False


def gh_write(name, obj):
    if not GH_ON:
        return False
    s = _store()
    if s["blocked"] or not gh_branch_ready():
        return False
    body_text = base64.b64encode(
        json.dumps(obj, separators=(",", ":")).encode()).decode()
    for _ in range(2):
        sha = s["sha"].get(name)
        if sha is None:
            _, sha, ok = gh_read(name)
            if not ok:
                return False
        body = {"message": f"update {name}", "content": body_text, "branch": GH_BRANCH}
        if sha:
            body["sha"] = sha
        try:
            r = _gh("PUT", f"contents/data/{name}", json=body)
        except Exception as e:
            s["err"] = f"Could not save to GitHub ({type(e).__name__})."
            return False
        if r.status_code in (200, 201):
            s["sha"][name] = r.json()["content"]["sha"]
            s["last"] = time.strftime("%d %b %H:%M UTC", time.gmtime())
            s["err"] = ""
            return True
        if r.status_code in (409, 422):
            s["sha"].pop(name, None)
            continue
        s["err"] = _why(r.status_code)
        return False
    return False


def gh_test():
    if not GH_ON:
        return "No GITHUB_TOKEN in Secrets yet."
    s = _store()
    s["err"] = ""
    if not gh_branch_ready():
        return f"❌ Could not open the '{GH_BRANCH}' branch. {s['err']}"
    _, _, ok = gh_read("history.json")
    if ok:
        s["blocked"] = False
    if gh_write("status.json", {"tested": time.strftime("%d %b %H:%M UTC", time.gmtime())}):
        return f"✅ Connected. Picks are saved to the '{GH_BRANCH}' branch."
    return f"❌ Could not save. {s['err']}"


def save_banner():
    """Plain-language status of whether predictions are being kept."""
    gs = _store()
    if not GH_ON:
        return False, ("⚠️ Predictions are saved only on this server and are lost "
                       "when the app restarts. Open History → ☁️ Backup (GitHub) "
                       "for the 3-step fix.")
    if gs["blocked"]:
        return False, ("⚠️ GitHub could not be read at start-up, so saving to GitHub "
                       "is paused. Open History → ☁️ Backup and tap Test connection.")
    if gs["err"]:
        return False, f"⚠️ Could not back up to GitHub. {gs['err']}"
    if gs["last"]:
        return True, f"✅ Predictions saved to GitHub (last save {gs['last']})."
    return True, "✅ GitHub backup is on. Saves happen when picks are made."


# ---------------- Saved files (local copy + GitHub backup) ----------------
def _local_read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _local_write(path, data):
    try:
        with open(path, "w") as f:
            json.dump(data, f)
    except Exception:
        pass


def _load_any(path, name, default):
    got = _local_read(path)
    if got is not None:
        return got
    if GH_ON:
        s = _store()
        obj, sha, ok = gh_read(name)
        if ok and obj is not None:
            s["sha"][name] = sha
            _local_write(path, obj)
            return obj
        if not ok:
            s["blocked"] = True   # never overwrite GitHub with an empty list
    return default


def load_history():
    return _load_any(HIST_PATH, "history.json", [])


def save_history(h):
    _local_write(HIST_PATH, h)
    gh_write("history.json", h)


def load_snap():
    return _load_any(SNAP_PATH, "snap.json", {})


def save_snap(s):
    cutoff = (pd.Timestamp.today().normalize() - 60 * ONE_DAY).strftime("%Y-%m-%d")
    s = {k: v for k, v in s.items() if k >= cutoff}
    _local_write(SNAP_PATH, s)
    gh_write("snap.json", s)


def load_marathon():
    return _load_any(MAR_PATH, "marathon.json", {})


def save_marathon(m):
    _local_write(MAR_PATH, m)
    gh_write("marathon.json", m)


def add_history(entries):
    hist = load_history()
    index = {e["key"]: e for e in hist}
    changed = False
    for e in entries:
        old = index.get(e["key"])
        if old is None:
            hist.append(e)
            index[e["key"]] = e
            changed = True
        else:
            if e.get("score") and not old.get("score"):
                old["score"] = e["score"]
                changed = True
            if e.get("data") and not old.get("data"):
                old["data"] = e["data"]
                changed = True
    if changed:
        save_history(hist)


def sync_from_github():
    s = _store()
    h, hs, ok1 = gh_read("history.json")
    sn, ss, ok2 = gh_read("snap.json")
    mr, ms, ok3 = gh_read("marathon.json")
    if not (ok1 and ok2 and ok3):
        return f"Could not reach GitHub. {s['err']}"
    s["blocked"] = False
    for nm, sha in (("history.json", hs), ("snap.json", ss), ("marathon.json", ms)):
        if sha:
            s["sha"][nm] = sha
    n = 0
    if h:
        local = load_history()
        idx = {e["key"]: e for e in local}
        for e in h:
            old = idx.get(e["key"])
            if old is None:
                local.append(e)
                n += 1
            elif e.get("score") and not old.get("score"):
                old["score"] = e["score"]
        save_history(local)
    if sn:
        local_s = load_snap()
        for iso, e in sn.items():
            local_s[iso] = e        # the saved (locked) list wins
        save_snap(local_s)
    if mr:
        local_m = load_marathon()
        for k, e in mr.items():
            local_m[k] = e
        save_marathon(local_m)
    return f"Loaded from GitHub: {n} new history rows."


# ---------------- Helpers ----------------
def clean(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


NOISE = {"fc", "wfc", "women", "womens", "ladies", "lionesses", "w", "afc",
         "cf", "sc", "club", "ac", "fk", "sk", "bk", "if", "the"}
GENERIC = {"united", "city", "real", "sporting", "athletic", "atletico", "club",
           "olympic", "dynamo", "inter", "town", "rovers", "wanderers", "borussia",
           "spartak", "lokomotiv", "racing", "deportivo", "national", "university"}
WOMEN_RE = re.compile(r"\b(women|womens|wfc|ladies|lionesses|feminin\w*|frauen)\b", re.I)


def is_women(name):
    n = str(name).strip()
    return bool(WOMEN_RE.search(n)) or bool(re.search(r"\bW$", n))


def slug_is_women(code):
    return bool(re.search(r"(^|\.)w(\.|$)|nwsl|femenil|wsl|women", code))


def prob_k(lh, la, k):
    """Chance both teams score at least k goals (k=1 is GG, k=2 is GG2+)."""
    return float((1 - poisson.cdf(k - 1, lh)) * (1 - poisson.cdf(k - 1, la)))


def result_icon(score, k):
    if not score:
        return "–"
    try:
        h, a = (int(x) for x in str(score).split("-"))
    except Exception:
        return "–"
    return "✅" if h >= k and a >= k else "❌"


# ---------------- Honest percentages (calibration) ----------------
CAL_DEFAULT = {"gg1": (26.0, 0.5), "gg2": (6.5, 0.5)}   # shown = a + b * raw
CAL_CAP = {"gg1": 72.0, "gg2": 40.0}


def fit_calibration(hist):
    """Learns how much to pull the raw numbers toward the real average.
    GG uses only picks saved with the new two-signal method (ver 2)."""
    cal = dict(CAL_DEFAULT)
    rows = []
    for e in hist:
        sc = e.get("score")
        if not sc or str(e.get("data", "")).startswith(("Estimated", "Partial")):
            continue
        try:
            h, a = (int(x) for x in str(sc).split("-"))
            v2 = 2 if int(e.get("ver", 1) or 1) == 2 else 1
            rows.append((float(e["gg1"]), float(e["gg2"]), h, a, v2))
        except Exception:
            continue
    n_v2 = 0
    if rows:
        arr = np.array(rows, dtype=float)
        n_v2 = int((arr[:, 4] == 2).sum())
        for key, idx, k, only_v2 in (("gg1", 0, 1, True), ("gg2", 1, 2, False)):
            sub = arr[arr[:, 4] == 2] if only_v2 else arr
            if len(sub) >= 40:
                x = sub[:, idx]
                y = ((sub[:, 2] >= k) & (sub[:, 3] >= k)).astype(float) * 100
                if x.std() > 1e-6:
                    b = float(np.cov(x, y, bias=True)[0, 1] / x.var())
                    b = min(max(b, 0.15), 1.0)
                    cal[key] = (float(y.mean() - b * x.mean()), b)
    return cal, n_v2


@lru_cache(maxsize=200000)
def raw_prob(lh, la, k):
    return prob_k(lh, la, k) * 100


def gg_raw(lh, la, bt):
    """GG raw chance: half the goals model, half the teams' own both-score habit."""
    return round(0.5 * raw_prob(lh, la, 1) + 0.5 * float(bt) * 100, 1)


# ---------------- Ratings from the results files ----------------
@st.cache_data
def load_results():
    frames = []
    for f in glob.glob("*.xlsx"):
        for sheet, d in pd.read_excel(f, sheet_name=None).items():
            d = d.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam",
                                  "HG": "FTHG", "AG": "FTAG"})
            need = ["HomeTeam", "AwayTeam", "FTHG", "FTAG"]
            if not all(c in d.columns for c in need):
                continue
            keep = need + [c for c in ("Season", "Country") if c in d.columns]
            d = d[keep].copy()
            d["FTHG"] = pd.to_numeric(d["FTHG"], errors="coerce")
            d["FTAG"] = pd.to_numeric(d["FTAG"], errors="coerce")
            d = d.dropna(subset=need)
            if d.empty:
                continue
            d["Div"] = d["Country"].astype(str) if "Country" in d.columns else sheet
            if "Season" in d.columns:
                d["Season"] = d["Season"].astype(str)
                d = d[d.groupby("Div")["Season"].transform(
                    lambda s: s.isin(sorted(s.unique())[-2:]))]
            frames.append(d[need + ["Div"]])
    return pd.concat(frames, ignore_index=True) if frames else None


@st.cache_data
def build_strengths(df):
    out = {}
    k, k2 = 4, 6
    for div, d in df.groupby("Div"):
        avg_h, avg_a = d["FTHG"].mean(), d["FTAG"].mean()
        avg_all = (avg_h + avg_a) / 2
        if avg_all == 0:
            continue
        lg_b = float(((d["FTHG"] >= 1) & (d["FTAG"] >= 1)).mean())
        att, dfn, bt = {}, {}, {}
        for t in set(d["HomeTeam"]) | set(d["AwayTeam"]):
            h = d[d["HomeTeam"] == t]
            a = d[d["AwayTeam"] == t]
            games = len(h) + len(a)
            scored = h["FTHG"].sum() + a["FTAG"].sum()
            conceded = h["FTAG"].sum() + a["FTHG"].sum()
            nb = int(((h["FTHG"] >= 1) & (h["FTAG"] >= 1)).sum()
                     + ((a["FTHG"] >= 1) & (a["FTAG"] >= 1)).sum())
            att[t] = (scored + k * avg_all) / (games + k) / avg_all
            dfn[t] = (conceded + k * avg_all) / (games + k) / avg_all
            bt[t] = (nb + k2 * lg_b) / (games + k2)
        out[div] = (att, dfn, avg_h, avg_a, bt)
    return out


results = load_results()
if results is None:
    st.error("No data files found. Upload the .xlsx files to the repo.")
    st.stop()
strengths = build_strengths(results)
GLOBAL_H = float(np.mean([s[2] for s in strengths.values()]))
GLOBAL_A = float(np.mean([s[3] for s in strengths.values()]))
KNOWN_FILE_COMPS = {v[0] for v in ESPN_COMPS.values() if v[1] is None or v[1] in strengths}

team_index, div_index = {}, {}
for _div, _s in strengths.items():
    div_index[_div] = {}
    for _t in _s[0]:
        div_index[_div][clean(_t)] = (_div, _t)
        team_index.setdefault(clean(_t), (_div, _t))


@lru_cache(maxsize=None)
def find_team(name, div=None, cutoff=0.75):
    c = clean(name)
    if not c:
        return None
    pool = team_index if div is None else div_index.get(div, {})
    if c in pool:
        return pool[c]
    best = difflib.get_close_matches(c, list(pool), n=1, cutoff=cutoff)
    return pool[best[0]] if best else None


def loose_find(name):
    toks = [t for t in clean(name).split() if t not in NOISE]
    c2 = " ".join(toks)
    if len(c2) < 3:
        return None
    t = find_team(c2, None, 0.8)
    if t:
        return t
    padded = f" {c2} "
    best = None
    for key, val in team_index.items():
        if len(key) >= 4 and f" {key} " in padded:
            if best is None or len(key) > len(best[0]):
                best = (key, val)
    return best[1] if best else None


def file_lams(h, a):
    hd, ht = h
    ad, at = a
    att_h = strengths[hd][0].get(ht, 1.0)
    def_h = strengths[hd][1].get(ht, 1.0)
    att_a = strengths[ad][0].get(at, 1.0)
    def_a = strengths[ad][1].get(at, 1.0)
    if hd == ad:
        avg_h, avg_a = strengths[hd][2], strengths[hd][3]
    else:
        avg_h = (strengths[hd][2] + strengths[ad][2]) / 2
        avg_a = (strengths[hd][3] + strengths[ad][3]) / 2
    return (float(np.clip(att_h * def_a * avg_h, 0.35, 3.0)),
            float(np.clip(att_a * def_h * avg_a, 0.25, 2.6)))


def file_btts(h, a):
    """Average both-teams-score habit of the two teams (0 to 1)."""
    bh = strengths[h[0]][4].get(h[1], BASE_BTTS)
    ba = strengths[a[0]][4].get(a[1], BASE_BTTS)
    return (bh + ba) / 2


# ---------------- Name matching ----------------
def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def _score(x):
    if isinstance(x, dict):
        x = x.get("value", x.get("displayValue"))
    try:
        return float(x)
    except Exception:
        return None


def search_query(name):
    q = clean(name)
    q = re.sub(r"\b(wfc|women|womens|ladies|lionesses|w)\b", " ", q)
    q = re.sub(r"\b(fc|afc|sc|cf)\b", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def query_variants(name):
    """Several ways to search for a team name: full, first two words, longest word."""
    q = search_query(name)
    out = [q] if q else []
    toks = q.split()
    if len(toks) > 2:
        out.append(" ".join(toks[:2]))
    if len(toks) > 1:
        cand = [t for t in toks if t not in GENERIC]
        if cand:
            t = max(cand, key=len)
            if len(t) >= 5:
                out.append(t)
    seen, res = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            res.append(x)
    return res


def _women_name(n):
    n = str(n).lower()
    return "women" in n or bool(re.search(r"\bw$", n.strip()))


@lru_cache(maxsize=200000)
def name_score(a, b):
    n, q = search_query(a), search_query(b)
    if not n or not q:
        return 0.0
    s = difflib.SequenceMatcher(None, n, q).ratio()
    if min(len(q), len(n)) >= 4 and (q in n or n in q):
        s = max(s, 0.85)
    return s


@lru_cache(maxsize=200000)
def same_team(a, b):
    x, y = search_query(a), search_query(b)
    if not x or not y:
        return False
    if x == y:
        return True
    if min(len(x), len(y)) >= 4 and (x in y or y in x):
        return True
    tx, ty = x.split(), y.split()
    s, l = (tx, ty) if len(tx) <= len(ty) else (ty, tx)
    if all(any(t2.startswith(t1) for t2 in l) for t1 in s):
        return True
    if x[0] == y[0]:
        return difflib.SequenceMatcher(None, x, y).ratio() >= 0.8
    return False


def best_match(q, cands):
    best = (0.0, None)
    for tid, nm in cands:
        s = name_score(nm, q)
        if s > best[0]:
            best = (s, tid)
    return best


# ---------------- Source 1: ESPN ----------------
@lru_cache(maxsize=None)
def all_slugs(bucket):
    """Every soccer competition ESPN lists, plus our own codes and extra_leagues.txt."""
    slugs = set(ESPN_COMPS) | set(EXTRA_DIR_CODES)
    try:
        page = 1
        while page <= 12:
            data = requests.get(
                "https://sports.core.api.espn.com/v2/sports/soccer/leagues",
                params={"limit": 1000, "page": page}, timeout=15,
                headers=HEADERS).json()
            for it in data.get("items") or []:
                m = re.search(r"/leagues/([^/?]+)", str(it.get("$ref", "")))
                if m:
                    slugs.add(m.group(1))
            if page >= int(data.get("pageCount") or 1):
                break
            page += 1
    except Exception:
        pass
    try:
        with open("extra_leagues.txt") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    slugs.add(s)
    except Exception:
        pass
    return sorted(s for s in slugs if not re.search(r"u\d{2}", s))


@lru_cache(maxsize=None)
def directory(bucket):
    """All teams from ESPN league team lists: list of (id, name, is_women)."""
    def fetch(code):
        url = ("https://site.api.espn.com/apis/site/v2/sports/soccer/"
               f"{code}/teams?limit=1000")
        try:
            data = requests.get(url, timeout=8, headers=HEADERS).json()
        except Exception:
            return []
        w = slug_is_women(code)
        out = []
        for d in _walk(data):
            if d.get("id") and d.get("displayName") and d.get("slug"):
                out.append((str(d["id"]), str(d["displayName"]), w))
        return out

    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(fetch, all_slugs(bucket)))
    seen, res = set(), []
    for part in parts:
        for t in part:
            if (t[0], t[2]) not in seen:
                seen.add((t[0], t[2]))
                res.append(t)
    return res


@lru_cache(maxsize=None)
def espn_team_id(name, women, bucket):
    """Backup: ESPN site search, trying several versions of the name."""
    q = search_query(name)
    if not q:
        return None
    best = (0.0, None)
    for v in query_variants(name):
        query = v + (" women" if women else "")
        url = ("https://site.web.api.espn.com/apis/common/v3/search"
               f"?region=us&lang=en&limit=15&query={requests.utils.quote(query)}")
        try:
            data = requests.get(url, timeout=8, headers=HEADERS).json()
        except Exception:
            continue
        cands, seen = [], set()
        for d in _walk(data):
            m = re.search(r"s:600~t:(\d+)", str(d.get("uid", "")))
            nm = d.get("displayName") or d.get("name")
            if m and nm and m.group(1) not in seen and women == _women_name(nm):
                seen.add(m.group(1))
                cands.append((m.group(1), str(nm)))
        s, tid = best_match(q, cands)
        if s > best[0]:
            best = (s, tid)
        if best[0] >= 0.6:
            break
    return best[1] if best[0] >= 0.6 else None


@lru_cache(maxsize=None)
def espn_recent(team_id, bucket):
    """Completed games of a team: (date, goals_for, goals_against, opp_id, opp_name)."""
    url = ("https://site.api.espn.com/apis/site/v2/sports/soccer/all/"
           f"teams/{team_id}/schedule")
    try:
        data = requests.get(url, timeout=8, headers=HEADERS).json()
    except Exception:
        return []
    now = pd.Timestamp.utcnow().tz_localize(None)
    games = []
    for e in data.get("events", []):
        try:
            comp = e["competitions"][0]
            stt = comp.get("status") or e.get("status") or {}
            t = stt.get("type", {})
            mine = opp = None
            oid, oname = "", ""
            for c in comp["competitors"]:
                s = _score(c.get("score"))
                if str(c["team"]["id"]) == str(team_id):
                    mine = s
                else:
                    opp = s
                    oid = str(c["team"].get("id", ""))
                    oname = str(c["team"].get("displayName", ""))
            if mine is None or opp is None:
                continue
            when = pd.to_datetime(e.get("date", ""), utc=True).tz_convert(None)
            done = bool(t.get("completed")) or t.get("state") == "post" or when < now
            if not done:
                continue
            games.append((e.get("date", ""), mine, opp, oid, oname))
        except Exception:
            continue
    games.sort()
    return games[-30:]


@st.cache_data(ttl=600)
def load_espn(start, end):
    rng = start if start == end else f"{start}-{end}"

    def fetch(code):
        url = ("https://site.api.espn.com/apis/site/v2/sports/soccer/"
               f"{code}/scoreboard?dates={rng}&limit=300")
        try:
            data = requests.get(url, timeout=8).json()
        except Exception:
            return []
        events = data.get("events") or []
        if not events:
            return []
        known = ESPN_COMPS.get(code)
        if known:
            label, div, is_cup = known
        else:
            try:
                label = str(data["leagues"][0]["name"])
            except Exception:
                label = code
            div, is_cup = None, False
        rows = []
        for e in events:
            try:
                state = e["status"]["type"]["state"]
                if state not in ("pre", "post"):
                    continue
                comp = e["competitions"][0]["competitors"]
                home = next(c for c in comp if c["homeAway"] == "home")
                away = next(c for c in comp if c["homeAway"] == "away")
                date = pd.to_datetime(e["date"], utc=True).tz_convert(None).normalize()
                score = None
                if state == "post":
                    hs, as_ = _score(home.get("score")), _score(away.get("score"))
                    if hs is not None and as_ is not None:
                        score = f"{int(hs)}-{int(as_)}"
                rows.append({
                    "Comp": label, "Div": div, "Cup": is_cup, "Date": date,
                    "HomeTeam": home["team"]["displayName"],
                    "AwayTeam": away["team"]["displayName"],
                    "hid": str(home["team"].get("id", "")),
                    "aid": str(away["team"].get("id", "")),
                    "state": state, "score": score, "src": "espn",
                })
            except Exception:
                continue
        return rows

    with ThreadPoolExecutor(16) as ex:
        out = list(ex.map(fetch, all_slugs(BUCKET)))
    return [r for part in out for r in part]


# ---------------- Source 2: TheSportsDB (free) ----------------
def _tsdb(path, **params):
    url = f"https://www.thesportsdb.com/api/v1/json/{SDB_KEY}/{path}"
    try:
        return requests.get(url, params=params, timeout=10, headers=HEADERS).json() or {}
    except Exception:
        return {}


@lru_cache(maxsize=None)
def tsdb_fixtures(iso, rb):
    data = _tsdb("eventsday.php", d=iso, s="Soccer")
    rows = []
    for e in data.get("events") or []:
        try:
            status = str(e.get("strStatus") or "").strip().lower()
            hs, as_ = e.get("intHomeScore"), e.get("intAwayScore")
            has = hs not in (None, "") and as_ not in (None, "")
            done = status in ("match finished", "ft", "aet", "pen", "finished") \
                or "finish" in status
            if has and done:
                state, score = "post", f"{int(float(hs))}-{int(float(as_))}"
            elif not has and (status in ("", "not started", "ns", "tbd")
                              or "not started" in status):
                state, score = "pre", None
            else:
                continue
            rows.append({
                "Comp": str(e.get("strLeague") or "Other"), "Div": None, "Cup": False,
                "Date": pd.Timestamp(e["dateEvent"]),
                "HomeTeam": str(e["strHomeTeam"]), "AwayTeam": str(e["strAwayTeam"]),
                "hid": str(e.get("idHomeTeam") or ""), "aid": str(e.get("idAwayTeam") or ""),
                "state": state, "score": score, "src": "tsdb"})
        except Exception:
            continue
    return rows


@lru_cache(maxsize=None)
def tsdb_team_id(name, women, bucket):
    q = search_query(name)
    if not q:
        return None
    best = (0.0, None)
    for v in query_variants(name):
        data = _tsdb("searchteams.php", t=v)
        cands = []
        for t in data.get("teams") or []:
            try:
                if str(t.get("strSport", "Soccer")).lower() != "soccer":
                    continue
                fem = "female" in str(t.get("strGender", "")).lower() \
                    or _women_name(t.get("strTeam", ""))
                if fem != women:
                    continue
                cands.append((str(t["idTeam"]), str(t["strTeam"])))
            except Exception:
                continue
        s, tid = best_match(q, cands)
        if s > best[0]:
            best = (s, tid)
        if best[0] >= 0.6:
            break
    return best[1] if best[0] >= 0.6 else None


@lru_cache(maxsize=None)
def tsdb_games(tid, bucket):
    """Last 5 results of a team from TheSportsDB (free key limit)."""
    data = _tsdb("eventslast.php", id=tid)
    out = []
    for e in data.get("results") or []:
        try:
            hs, as_ = int(float(e["intHomeScore"])), int(float(e["intAwayScore"]))
            home = str(e.get("idHomeTeam")) == str(tid)
            gf, ga = (hs, as_) if home else (as_, hs)
            oname = e["strAwayTeam"] if home else e["strHomeTeam"]
            oid = e.get("idAwayTeam") if home else e.get("idHomeTeam")
            out.append((str(e.get("dateEvent", "")) + "T00:00:00Z", gf, ga,
                        str(oid), str(oname)))
        except Exception:
            continue
    out.sort()
    return out


# ---------------- Source 3: API-Football (optional key) ----------------
@lru_cache(maxsize=None)
def af_fixtures(iso, rb):
    if not AF_KEY:
        return []
    try:
        data = requests.get("https://v3.football.api-sports.io/fixtures",
                            params={"date": iso}, timeout=15,
                            headers={"x-apisports-key": AF_KEY}).json() or {}
    except Exception:
        return []
    rows = []
    for f in data.get("response") or []:
        try:
            short = f["fixture"]["status"]["short"]
            if short in ("NS", "TBD"):
                state, score = "pre", None
            elif short in ("FT", "AET", "PEN"):
                hs, as_ = f["goals"]["home"], f["goals"]["away"]
                if hs is None or as_ is None:
                    continue
                state, score = "post", f"{int(hs)}-{int(as_)}"
            else:
                continue
            rows.append({
                "Comp": f"{f['league']['country']} - {f['league']['name']}",
                "Div": None, "Cup": False, "Date": pd.Timestamp(iso),
                "HomeTeam": f["teams"]["home"]["name"],
                "AwayTeam": f["teams"]["away"]["name"],
                "hid": str(f["teams"]["home"]["id"]), "aid": str(f["teams"]["away"]["id"]),
                "state": state, "score": score, "src": "af"})
        except Exception:
            continue
    return rows


# ---------------- All sources merged ----------------
@st.cache_data(ttl=600)
def all_matches(start_iso, end_iso):
    """Matches from every source between two dates (YYYY-MM-DD), duplicates removed."""
    s, e = pd.Timestamp(start_iso), pd.Timestamp(end_iso)
    rows = list(load_espn(s.strftime("%Y%m%d"), e.strftime("%Y%m%d")))
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(s, e)]
    extra = []
    with ThreadPoolExecutor(4) as ex:
        for part in ex.map(lambda d: tsdb_fixtures(d, RB), dates):
            extra += part
        if AF_KEY:
            for part in ex.map(lambda d: af_fixtures(d, RB), dates):
                extra += part
    by_date = {}
    for r in rows:
        by_date.setdefault(r["Date"], []).append(r)
    for r in extra:
        dup = False
        for off in (-1, 0, 1):
            for x in by_date.get(r["Date"] + off * ONE_DAY, []):
                if same_team(r["HomeTeam"], x["HomeTeam"]) and \
                        same_team(r["AwayTeam"], x["AwayTeam"]):
                    dup = True
                    break
            if dup:
                break
        if not dup:
            by_date.setdefault(r["Date"], []).append(r)
            rows.append(r)
    return rows


def score_for(home, away, posts):
    """Final score from a list of finished matches, or None."""
    for r in posts:
        if same_team(home, r["HomeTeam"]) and same_team(away, r["AwayTeam"]):
            return r["score"]
    for r in posts:
        if same_team(home, r["AwayTeam"]) and same_team(away, r["HomeTeam"]):
            a, b = r["score"].split("-")
            return f"{b}-{a}"
    return None


# ---------------- Team form ----------------
def merge_games(a, b):
    out = list(a)
    for x in b:
        try:
            dx = pd.to_datetime(x[0], utc=True).tz_convert(None).normalize()
        except Exception:
            continue
        dup = False
        for y in a:
            try:
                dy = pd.to_datetime(y[0], utc=True).tz_convert(None).normalize()
            except Exception:
                continue
            if abs((dx - dy).days) <= 1 and same_team(x[4], y[4]):
                dup = True
                break
        if not dup:
            out.append(x)
    out.sort()
    return out


def stats_of(games):
    """Team form: (attack, defence, games, both-score habit), all pulled toward the
    average so a few games can't mislead."""
    g = games[-12:]
    if len(g) < 4:
        return None
    n, k = len(g), 8
    sc = sum(x[1] for x in g)
    co = sum(x[2] for x in g)
    nb = sum(1 for x in g if x[1] >= 1 and x[2] >= 1)
    return ((sc + k * BASE_RATE) / (n + k), (co + k * BASE_RATE) / (n + k), n,
            (nb + 6 * BASE_BTTS) / (n + 6))


NEUTRAL = (BASE_RATE, BASE_RATE, 0, BASE_BTTS)


@lru_cache(maxsize=None)
def lookup(key, bucket):
    """Find a team across sources and read its form. Returns (stats or None, info)."""
    name, women = key
    info = {"id": None, "why": ""}
    q = search_query(name)
    if not q:
        info["why"] = "name too short to search"
        return None, info
    cands = [(i, n) for i, n, w in directory(bucket) if w == women]
    s, tid = best_match(q, cands)
    if s < 0.6:
        tid = None
    if not tid:
        tid = espn_team_id(name, women, bucket)
    g = list(espn_recent(tid, bucket)) if tid else []
    used = ["ESPN"] if g else []
    if len(g) < 4:
        t2 = tsdb_team_id(name, women, bucket)
        if t2:
            g2 = tsdb_games(t2, bucket)
            if g2:
                g = merge_games(g, g2)
                used.append("TheSportsDB")
    info["id"] = tid
    if not tid and not g:
        info["why"] = "team not found on any source"
        return None, info
    st_ = stats_of(g)
    if not st_:
        info["why"] = f"found ({', '.join(used) or 'no games'}), but only {len(g)} recent games"
        return None, info
    info["why"] = "ok"
    return st_, info


def live_lams(sh, sa):
    return (float(np.clip((sh[0] + sa[1]) / 2 * 1.08, 0.40, 2.6)),
            float(np.clip((sa[0] + sh[1]) / 2 * 0.95, 0.30, 2.3)))


def flat_lams():
    return (float(np.clip(GLOBAL_H, 0.5, 2.2)), float(np.clip(GLOBAL_A, 0.4, 2.0)))


def team_stats(src, tid, name, fb=True):
    g = []
    if src == "espn" and tid:
        g = espn_recent(tid, BUCKET)
    elif src == "tsdb" and tid:
        g = tsdb_games(tid, BUCKET)
    s = stats_of(g)
    if s or not fb:
        return s
    return lookup((name, is_women(name)), BUCKET)[0]


def check_results(hist):
    today = pd.Timestamp.today().normalize()
    pend = [e for e in hist if not e.get("score")
            and pd.Timestamp(e["match_date"]) <= today]
    if not pend:
        return 0
    lo = min(pd.Timestamp(e["match_date"]) for e in pend) - ONE_DAY
    hi = min(max(pd.Timestamp(e["match_date"]) for e in pend) + 3 * ONE_DAY, today)
    posts = [r for r in all_matches(lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d"))
             if r["state"] == "post" and r["score"]]
    changed = 0
    for e in pend:
        md = pd.Timestamp(e["match_date"])
        near = [r for r in posts if md - ONE_DAY <= r["Date"] <= md + 3 * ONE_DAY]
        sc = score_for(e["home"], e["away"], near)
        if sc:
            e["score"] = sc
            changed += 1
    return changed


def infer_data(row):
    d = row.get("data")
    if isinstance(d, str) and d.strip():
        return d
    c = row.get("comp") or ""
    if c == "Slip":
        return "Not recorded (slip)"
    if c in KNOWN_FILE_COMPS:
        return "League files (inferred)"
    if c and c != "Unknown":
        return "Live results (inferred)"
    return "Not recorded"


# ---------------- Performance tables ----------------
GG2_EDGES = [0, 10, 14, 18, 22, 30, 101]
GG2_LABELS = ["<10", "10-14", "14-18", "18-22", "22-30", "30+"]
GG1_EDGES = [0, 40, 50, 55, 60, 65, 101]
GG1_LABELS = ["<40", "40-50", "50-55", "55-60", "60-65", "65+"]
GG2_CUTS = [10, 14, 18, 22, 26, 30]
GG1_CUTS = [40, 50, 55, 60, 65, 70]


def comp_lookup(snap):
    m = {}
    for iso, e in snap.items():
        for r in e.get("rows", []):
            m[(iso, r["Match"])] = r["Competition"]
    return m


def bin_table(d, chance_col, hit_col, edges, labels):
    d = d.copy()
    d["Range"] = pd.cut(d[chance_col], bins=edges, labels=labels, right=False)
    g = d.groupby("Range", observed=True).agg(
        Matches=(hit_col, "size"), Hits=(hit_col, "sum"), Pred=(chance_col, "mean"))
    g = g.reset_index()
    g["Range"] = g["Range"].astype(str)
    g["Hit rate %"] = (g["Hits"] / g["Matches"] * 100).round(1)
    g["Predicted %"] = g["Pred"].round(1)
    return g[["Range", "Matches", "Hits", "Hit rate %", "Predicted %"]]


def cut_table(d, chance_col, hit_col, cuts):
    rows = []
    for t in cuts:
        sub = d[d[chance_col] >= t]
        n = len(sub)
        hits = int(sub[hit_col].sum()) if n else 0
        rows.append({"Minimum %": t, "Picks kept": n, "Hits": hits,
                     "Hit rate %": round(hits / n * 100, 1) if n else None})
    return pd.DataFrame(rows)


# ---------------- Backtest on past matches ----------------
@st.cache_data
def load_dated():
    frames = []
    for f in glob.glob("*.xlsx"):
        for sheet, d in pd.read_excel(f, sheet_name=None).items():
            d = d.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam",
                                  "HG": "FTHG", "AG": "FTAG"})
            need = ["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"]
            if not all(c in d.columns for c in need):
                continue
            keep = need + (["Country"] if "Country" in d.columns else [])
            d = d[keep].copy()
            d["FTHG"] = pd.to_numeric(d["FTHG"], errors="coerce")
            d["FTAG"] = pd.to_numeric(d["FTAG"], errors="coerce")
            d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce")
            d = d.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"])
            if d.empty:
                continue
            d["Div"] = d["Country"].astype(str) if "Country" in d.columns else sheet
            frames.append(d[["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date", "Div"]])
    return pd.concat(frames, ignore_index=True) if frames else None


@st.cache_data(show_spinner=False)
def run_backtest():
    """Replay past matches in date order. Each match is rated using only the games
    played before it, then compared with what really happened."""
    raw = load_dated()
    if raw is None:
        return None
    recs = []
    k, k2 = 4, 6
    for div, d in raw.groupby("Div"):
        d = d.sort_values("Date")
        if len(d) < 120:
            continue
        sc = {}
        lg_h = lg_a = lg_n = lg_b = 0.0
        for ht, at, hg, ag in zip(d["HomeTeam"], d["AwayTeam"], d["FTHG"], d["FTAG"]):
            b = 1 if (hg >= 1 and ag >= 1) else 0
            if lg_n >= 60:
                s_h, s_a = sc.get(ht), sc.get(at)
                if s_h and s_a and s_h[2] >= 8 and s_a[2] >= 8:
                    avg_h, avg_a = lg_h / lg_n, lg_a / lg_n
                    avg_all = (avg_h + avg_a) / 2
                    lgb = lg_b / lg_n
                    if avg_all > 0:
                        att_h = (s_h[0] + k * avg_all) / (s_h[2] + k) / avg_all
                        def_h = (s_h[1] + k * avg_all) / (s_h[2] + k) / avg_all
                        att_a = (s_a[0] + k * avg_all) / (s_a[2] + k) / avg_all
                        def_a = (s_a[1] + k * avg_all) / (s_a[2] + k) / avg_all
                        lh = min(max(att_h * def_a * avg_h, 0.35), 3.0)
                        la = min(max(att_a * def_h * avg_a, 0.25), 2.6)
                        e_h, e_a = math.exp(-lh), math.exp(-la)
                        p1 = (1 - e_h) * (1 - e_a)
                        p2 = (1 - e_h * (1 + lh)) * (1 - e_a * (1 + la))
                        bh = (s_h[3] + k2 * lgb) / (s_h[2] + k2)
                        ba = (s_a[3] + k2 * lgb) / (s_a[2] + k2)
                        recs.append((p1 * 100, p2 * 100, (bh + ba) / 2 * 100, b,
                                     1 if (hg >= 2 and ag >= 2) else 0))
            for t, gf, ga in ((ht, hg, ag), (at, ag, hg)):
                s = sc.setdefault(t, [0.0, 0.0, 0, 0])
                s[0] += gf
                s[1] += ga
                s[2] += 1
                s[3] += b
            lg_h += hg
            lg_a += ag
            lg_n += 1
            lg_b += b
    if not recs:
        return None
    df = pd.DataFrame(recs, columns=["p1", "p2", "bt", "y1", "y2"])
    df["bl"] = 0.5 * df["p1"] + 0.5 * df["bt"]
    return df


# ---------------- Slip reading ----------------
@st.cache_data
def ocr_image(data: bytes):
    im = Image.open(io.BytesIO(data)).convert("L")
    im = im.resize((im.width * 2, im.height * 2))
    return pytesseract.image_to_string(im, config="--psm 6")


VS = re.compile(r"\s+(?:vs\.?|v)\s+|\s+[-–—]\s+", re.I)


def parse_matches(txt):
    out = []
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = VS.split(line, maxsplit=1)
        if len(parts) != 2:
            continue
        h, a = parts
        h = re.sub(r"^[^A-Za-z]*(?:yes|no)\b[\s:.\-]*", "", h, flags=re.I)
        h = re.sub(r"[^\w&' .\-]+", " ", h).strip()
        a = re.sub(r"\b(?:going|gg|goals?)\b.*$", "", a, flags=re.I)
        a = re.sub(r"\d+[.,]\d+\s*$", "", a)
        a = re.sub(r"[^\w&' .\-]+", " ", a).strip()
        if len(h) >= 3 and len(a) >= 3:
            out.append((h, a))
    return out


# ---------------- Calibration and sidebar ----------------
CAL, N_CAL = fit_calibration(load_history())


def cal_pct(raw, key):
    a, b = CAL[key]
    return float(np.clip(a + b * float(raw), 1.0, CAL_CAP[key]))


with st.sidebar:
    st.header("Settings")
    min2 = st.slider("GG2+ is strong from (%)", 8, 30, 14)
    min1 = st.slider("GG is strong from (%)", 30, 80, 55)
    agree = st.checkbox("Both signals must agree (fewer, steadier picks)", value=True)
    reliable = st.checkbox("Reliable leagues only (full-season ratings)", value=True)
    st.caption(f"Scanning {len(all_slugs(BUCKET))} ESPN leagues")
    st.caption("Other sources: TheSportsDB ✅ · API-Football "
               + ("✅" if AF_KEY else "⚪ (no key added)"))
    st.caption("Saved picks: " + ("GitHub backup ✅" if GH_ON
                                  else "⚪ local only (lost on restart)"))
    st.caption(f"GG chances adjusted using {N_CAL} new results"
               if N_CAL >= 40 else
               f"GG chances use the default adjustment ({N_CAL} of 40 new results needed to learn it)")
    if st.button("Reload match data", use_container_width=True):
        st.cache_data.clear()
        tsdb_fixtures.cache_clear()
        af_fixtures.cache_clear()
        st.rerun()

CFG2 = st.column_config.ProgressColumn("GG2+ %", min_value=0, max_value=100,
                                       format="%.1f%%")
CFG1 = st.column_config.ProgressColumn("GG %", min_value=0, max_value=100,
                                       format="%.1f%%")
CFGM = st.column_config.ProgressColumn("Chance %", min_value=0, max_value=100,
                                       format="%.1f%%")


def add_chances(df):
    df = df.copy()
    df["raw2"] = [round(raw_prob(a, b, 2), 1) for a, b in zip(df["lh"], df["la"])]
    p1 = [raw_prob(a, b, 1) for a, b in zip(df["lh"], df["la"])]
    if "bt" in df.columns:
        df["raw1"] = [round(0.5 * p + 0.5 * float(b), 1) for p, b in zip(p1, df["bt"])]
    else:
        df["raw1"] = [round(p, 1) for p in p1]
    df["GG2+ %"] = [round(cal_pct(x, "gg2"), 1) for x in df["raw2"]]
    df["GG %"] = [round(cal_pct(x, "gg1"), 1) for x in df["raw1"]]
    df["Exp. goals"] = [f"{a:.1f} - {b:.1f}" for a, b in zip(df["lh"], df["la"])]
    return df


def rate_day(day_fx):
    """Work out the chances for one day's matches. Every match gets a rating
    and a Data label (League files, Live results, Partial, or Estimated)."""
    rated, pending = [], []
    for r in day_fx:
        lams = None
        if r["Div"] and r["Div"] in strengths:
            h = find_team(r["HomeTeam"], r["Div"], 0.7)
            a = find_team(r["AwayTeam"], r["Div"], 0.7)
            if h and a and h != a:
                lams = (*file_lams(h, a), "League files", file_btts(h, a))
        elif r["Cup"]:
            h = find_team(r["HomeTeam"], None, 0.85)
            a = find_team(r["AwayTeam"], None, 0.85)
            if h and a and h != a:
                lams = (*file_lams(h, a), "League files", file_btts(h, a))
        if lams:
            rated.append((r, lams))
        else:
            pending.append(r)
    if pending:
        def work(r):
            return (team_stats(r["src"], r["hid"], r["HomeTeam"], fb=False),
                    team_stats(r["src"], r["aid"], r["AwayTeam"], fb=False))
        with ThreadPoolExecutor(12) as ex:
            outs = list(ex.map(work, pending))
        # second pass: slower name search, limited so the page stays quick
        todo = [i for i, (sh, sa) in enumerate(outs) if not (sh and sa)][:40]

        def redo(i):
            r = pending[i]
            return (i, team_stats(r["src"], r["hid"], r["HomeTeam"], fb=True),
                    team_stats(r["src"], r["aid"], r["AwayTeam"], fb=True))
        with ThreadPoolExecutor(6) as ex:
            for i, sh, sa in ex.map(redo, todo):
                outs[i] = (sh, sa)
        for r, (sh, sa) in zip(pending, outs):
            if sh and sa:
                rated.append((r, (*live_lams(sh, sa), "Live results",
                                  (sh[3] + sa[3]) / 2)))
            elif sh or sa:
                sx = sh or sa
                rated.append((r, (*live_lams(sh or NEUTRAL, sa or NEUTRAL),
                                  "Partial (one team)",
                                  0.5 * sx[3] + 0.5 * BASE_BTTS)))
            else:
                rated.append((r, (*flat_lams(), "Estimated", BASE_BTTS)))
    stamp = time.strftime("%d %b %H:%M", time.gmtime())
    rows = []
    for r, (lh, la, src, bt) in rated:
        rows.append({
            "Match": f"{r['HomeTeam']} v {r['AwayTeam']}",
            "Home": r["HomeTeam"], "Away": r["AwayTeam"],
            "Competition": r["Comp"], "lh": float(lh), "la": float(la),
            "gg2": round(raw_prob(lh, la, 2), 1),
            "gg1": gg_raw(lh, la, bt),
            "bt": round(float(bt) * 100, 1),
            "Data": src, "hid": r["hid"], "pre": r["state"] == "pre",
            "locked": stamp, "src": r["src"]})
    return rows


def build_marathon(start, days, market, bar=None):
    """Take every upcoming match in the week and keep the 20 with the best chance.
    Days are looked up one at a time (like Daily picks) and reuse locked daily lists.
    Nothing is locked here: lists only lock on match day.
    Returns (top20, matches_found, matches_with_data, note, day_log)."""
    key = "gg1" if market == "GG" else "gg2"
    snap = load_snap()
    rows, log = [], []
    for i in range(days):
        d = start + i * ONE_DAY
        iso = d.strftime("%Y-%m-%d")
        if bar is not None:
            bar.progress(i / days, text=f"Day {i + 1} of {days}: {d.strftime('%a %d %b')}")
        fx = all_matches(iso, iso)
        day_fx = [r for r in fx if r["Date"] == d and r["state"] == "pre"]
        pre_names = {f"{r['HomeTeam']} v {r['AwayTeam']}" for r in day_fx}
        saved = snap.get(iso)
        use_saved = bool(saved and saved.get("rows") and saved.get("made", "") == iso)
        if use_saved:
            day_rows = [dict(r) for r in saved["rows"]
                        if r.get("pre") and (not pre_names or r["Match"] in pre_names)]
            origin = "locked daily list"
        elif day_fx:
            day_rows = rate_day(day_fx)
            origin = "rated now (preview)"
        else:
            day_rows, origin = [], "no matches found"
        for r in day_rows:
            r2 = dict(r)
            r2["iso"] = iso
            r2["Date"] = d.strftime("%d %b")
            rows.append(r2)
        log.append({
            "Day": d.strftime("%a %d %b"),
            "Not started": len(day_fx),
            "Rated": len(day_rows),
            "League files": sum(1 for r in day_rows if r["Data"] == "League files"),
            "Live results": sum(1 for r in day_rows if r["Data"] == "Live results"),
            "Weak data": sum(1 for r in day_rows if r["Data"] not in REAL),
            "From": origin})
    if bar is not None:
        bar.progress(1.0, text="Choosing the best 20...")

    def by_chance(r):
        return cal_pct(r[key], key)

    lf = sorted([r for r in rows if r["Data"] == "League files"], key=by_chance, reverse=True)
    lv = sorted([r for r in rows if r["Data"] == "Live results"], key=by_chance, reverse=True)
    note = ""
    if reliable:
        pool = list(lf)
        if len(pool) < 20 and lv:
            add = lv[:20 - len(pool)]
            pool += add
            note = (f"Only {len(lf)} matches this week had full league data, so "
                    f"{len(add)} 'Live results' matches were added to reach 20.")
    else:
        pool = lf + lv
    pool = sorted(pool, key=by_chance, reverse=True)[:20]
    return pool, len(rows), len(lf) + len(lv), note, log


TODAY = pd.Timestamp.today().normalize()
TODAY_ISO = TODAY.strftime("%Y-%m-%d")

# ---------------- Page ----------------
st.title("⚽ GG Predictor")
tab_slip, tab_daily, tab_mar, tab_hist, tab_bt = st.tabs(
    ["📷 My slip", "📅 Daily picks", "🏃 Marathon", "🕘 History", "🧪 Backtest"])

# ======== My slip ========
with tab_slip:
    ups = st.file_uploader("Upload slip pictures", type=["png", "jpg", "jpeg"],
                           accept_multiple_files=True)
    pasted = st.text_area("Or paste matches (Arsenal v Chelsea, one per line)", height=90)

    texts = [pasted] if pasted.strip() else []
    if ups:
        if pytesseract is None:
            st.warning("Picture reading is not installed. Paste the list instead.")
        else:
            fails = []
            for f in ups:
                try:
                    texts.append(ocr_image(f.getvalue()))
                except Exception as e:
                    fails.append(f"{f.name} ({type(e).__name__})")
            if fails:
                st.warning("Could not read: " + ", ".join(fails))

    if texts:
        parsed, seen_pairs = [], set()
        for t in texts:
            for pair in parse_matches(t):
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    parsed.append(pair)

        with st.expander(f"{len(parsed)} matches found (fix mistakes here)"):
            base = pd.DataFrame(parsed, columns=["Home", "Away"])
            edited = st.data_editor(base, num_rows="dynamic", use_container_width=True,
                                    key=f"ed_{len(parsed)}_{len(ups) if ups else 0}")
            if st.checkbox("Show raw text read from the pictures"):
                st.text("\n\n-----\n\n".join(texts))

        pairs = [(str(r["Home"]), str(r["Away"])) for _, r in edited.dropna().iterrows()]
        keys = sorted({(n, is_women(h) or is_women(a)) for h, a in pairs for n in (h, a)})
        with st.spinner("Looking up each team on all sources (the first time takes a while)..."):
            directory(BUCKET)
            with ThreadPoolExecutor(6) as ex:
                looked = dict(zip(keys, ex.map(lambda k: lookup(k, BUCKET), keys)))
            fin_posts = [r for r in all_matches(
                (TODAY - 7 * ONE_DAY).strftime("%Y-%m-%d"), TODAY_ISO)
                if r["state"] == "post" and r["score"]]

        rows, weak = [], []
        for hn, an in pairs:
            women = is_women(hn) or is_women(an)
            sh, ih = looked[(hn, women)]
            sa, ia = looked[(an, women)]
            if sh and sa:
                lh, la = live_lams(sh, sa)
                src = "Live results"
                bt = (sh[3] + sa[3]) / 2
            else:
                h = None if women else loose_find(hn)
                a = None if women else loose_find(an)
                if h and a and h != a:
                    lh, la = file_lams(h, a)
                    src = "League files"
                    bt = file_btts(h, a)
                elif sh or sa:
                    sx = sh or sa
                    lh, la = live_lams(sh or NEUTRAL, sa or NEUTRAL)
                    src = "Partial (one team)"
                    bt = 0.5 * sx[3] + 0.5 * BASE_BTTS
                    weak.append({"Match": f"{hn} v {an}", "Home team": ih["why"],
                                 "Away team": ia["why"]})
                else:
                    lh, la = flat_lams()
                    src = "Estimated"
                    bt = BASE_BTTS
                    weak.append({"Match": f"{hn} v {an}", "Home team": ih["why"],
                                 "Away team": ia["why"]})
            score = score_for(hn, an, fin_posts)
            rows.append({"Home": hn, "Away": an, "Match": f"{hn} v {an}",
                         "lh": lh, "la": la, "bt": round(float(bt) * 100, 1),
                         "Data": src, "hid": ih["id"] or "",
                         "Score": score or ""})

        if not rows:
            st.warning("No matches found in your list.")
        else:
            df_slip = add_chances(pd.DataFrame(rows))
            df_slip["Team GG %"] = df_slip["bt"]
            df_slip["GG2+ result"] = [result_icon(s, 2) for s in df_slip["Score"]]
            df_slip["GG result"] = [result_icon(s, 1) for s in df_slip["Score"]]

            rank = st.radio("Rank my best 7 by", ["GG2+", "GG"], horizontal=True)
            use_weak = st.checkbox("Include matches with weak data in the ranking",
                                   value=False)
            pool = df_slip if use_weak else df_slip[df_slip["Data"].isin(REAL)]
            col = "GG2+ %" if rank == "GG2+" else "GG %"
            mn = min2 if rank == "GG2+" else min1
            if pool.empty:
                st.warning("None of these matches has enough team data to rank. "
                           "See 'All your matches' below.")
                top = pool
            else:
                top = pool.sort_values(col, ascending=False).head(7).copy()
                ok_ = top[col] >= mn
                if rank == "GG" and agree:
                    ok_ = ok_ & (top["bt"] >= 55)
                top["Verdict"] = np.where(ok_, "Strong", "Weak")
                st.dataframe(top[["Match", "GG2+ %", "GG %", "Team GG %", "Score",
                                  "GG2+ result", "GG result", "Verdict", "Data"]],
                             hide_index=True, use_container_width=True,
                             column_config={"GG2+ %": CFG2, "GG %": CFG1})
                if (top["Verdict"] == "Strong").sum() == 0:
                    st.info(f"None pass your {rank} test. Skipping is reasonable.")
            n_weak = int((~df_slip["Data"].isin(REAL)).sum())
            played = int((df_slip["Score"] != "").sum())
            st.caption(f"{len(rows)} matches analysed. {n_weak} have weak data "
                       "(partial or estimated) and are kept out of the ranking. "
                       f"{played} already played, with scores shown. "
                       "'Team GG %' is how often both teams scored in their recent games.")

            with st.expander("All your matches (every match, with how it was rated)"):
                st.dataframe(df_slip[["Match", "GG2+ %", "GG %", "Team GG %", "Score",
                                      "GG2+ result", "GG result", "Data"]],
                             hide_index=True, use_container_width=True,
                             column_config={"GG2+ %": CFG2, "GG %": CFG1})
                st.caption("League files and Live results use real team data. "
                           "Partial means only one team was found. Estimated means "
                           "no team data at all, only the league average, so its "
                           "percentage says nothing about that match.")
            if weak:
                with st.expander(f"Why {len(weak)} matches have weak data"):
                    st.dataframe(pd.DataFrame(weak), hide_index=True,
                                 use_container_width=True)

            picked = {}
            if not pool.empty:
                for _, r in pool.sort_values("GG2+ %", ascending=False).head(7).iterrows():
                    picked.setdefault(r["Match"], set()).add("GG2+")
                for _, r in pool.sort_values("GG %", ascending=False).head(7).iterrows():
                    picked.setdefault(r["Match"], set()).add("GG")
            entries = []
            for _, r in df_slip.iterrows():
                entries.append({
                    "key": f"Slip|{TODAY_ISO}|{r['Match']}", "saved": TODAY_ISO,
                    "match_date": TODAY_ISO, "source": "Slip", "comp": "Slip",
                    "home": r["Home"], "away": r["Away"],
                    "gg2": float(r["raw2"]), "gg1": float(r["raw1"]), "ver": 2,
                    "picked": ", ".join(sorted(picked[r["Match"]])) if r["Match"] in picked else "—",
                    "data": r["Data"],
                    "hid": r["hid"], "score": r["Score"] or None})
            add_history(entries)
            ok, msg = save_banner()
            (st.caption if ok else st.warning)(msg + " Find this slip under History → Slips.")

# ======== Daily picks ========
with tab_daily:
    period = st.selectbox("Period", ["Today", "Tomorrow", "Next 3 days", "Next 7 days",
                                     "Yesterday", "Last 3 days"])
    start, end = {
        "Today": (TODAY, TODAY), "Tomorrow": (TODAY + ONE_DAY, TODAY + ONE_DAY),
        "Next 3 days": (TODAY, TODAY + 3 * ONE_DAY),
        "Next 7 days": (TODAY, TODAY + 7 * ONE_DAY),
        "Yesterday": (TODAY - ONE_DAY, TODAY - ONE_DAY),
        "Last 3 days": (TODAY - 3 * ONE_DAY, TODAY - ONE_DAY),
    }[period]

    refresh = st.button("🔄 Refresh picks (re-rates today and later days)")

    with st.spinner("Loading matches from every league (the first time can take a minute)..."):
        fx = all_matches(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    by_date = {}
    for r in fx:
        by_date.setdefault(r["Date"].strftime("%Y-%m-%d"), []).append(r)

    snap = load_snap()
    snap_changed = False
    drows = []
    preview_days = 0
    with st.spinner("Preparing picks..."):
        for d in pd.date_range(start, end):
            iso = d.strftime("%Y-%m-%d")
            day_fx = by_date.get(iso, [])
            entry = snap.get(iso)
            future = d > TODAY
            if future and entry is not None and not entry.get("preview"):
                entry = None      # an old list locked too early: show a fresh preview
            stale = bool(d == TODAY and entry is not None
                         and entry.get("made", "") != iso)
            want = entry is None or stale or (refresh and d >= TODAY)
            if want and day_fx:
                rows_ = rate_day(day_fx)
                if rows_:
                    entry = {"rough": bool(d < TODAY), "rows": rows_,
                             "made": "" if future else TODAY_ISO, "preview": future}
                    if not future:
                        snap[iso] = entry
                        snap_changed = True
            if not entry:
                continue
            if entry.get("preview"):
                preview_days += 1
            live = {f"{r['HomeTeam']} v {r['AwayTeam']}": r for r in day_fx}
            posts = [r for r in day_fx if r["state"] == "post" and r["score"]]
            for row in entry["rows"]:
                lv = live.get(row["Match"])
                sc = lv["score"] if lv and lv["score"] else ""
                if not sc:
                    sc = score_for(row["Home"], row["Away"], posts) or ""
                drows.append({**row, "iso": iso, "Date": d.strftime("%d %b"),
                              "Score": sc, "rough": entry.get("rough", False)})
    if snap_changed:
        save_snap(snap)

    counts = {}
    for r in fx:
        counts.setdefault((r["Comp"], r["src"]), [0, 0, 0])[0] += 1
    for r in drows:
        k_ = (r["Competition"], r.get("src", "espn"))
        counts.setdefault(k_, [0, 0, 0])
        if r["Data"] in REAL:
            counts[k_][1] += 1
        else:
            counts[k_][2] += 1

    if not drows:
        st.info("No rated matches for this period. Try a different period.")
    else:
        df_d = pd.DataFrame(drows)
        if "bt" not in df_d.columns:
            df_d["bt"] = np.nan
        df_d["Team GG %"] = df_d["bt"]
        df_d["GG2+ %"] = [round(cal_pct(x, "gg2"), 1) for x in df_d["gg2"]]
        df_d["GG %"] = [round(cal_pct(x, "gg1"), 1) for x in df_d["gg1"]]
        df_d["Exp. goals"] = [f"{a:.1f} - {b:.1f}" for a, b in zip(df_d["lh"], df_d["la"])]
        df_d["GG2+ result"] = [result_icon(s, 2) for s in df_d["Score"]]
        df_d["GG result"] = [result_icon(s, 1) for s in df_d["Score"]]

        c1, c2, c3 = st.columns(3)
        sort_by = c1.selectbox("Sort by", ["GG2+ %", "GG %", "Date"])
        top_n = c2.selectbox("Show", ["10", "20", "50", "All"])
        only_strong = c3.checkbox("Strong only", value=True)

        def gg_strong(frame):
            ok_ = frame["GG %"] >= min1
            if agree:
                ok_ = ok_ & (frame["bt"].fillna(100) >= 55)
            return ok_

        view = df_d.copy()
        hidden = 0
        if reliable:
            hidden = int((view["Data"] != "League files").sum())
            view = view[view["Data"] == "League files"]
        if only_strong:
            view = view[view["Data"].isin(REAL)
                        & ((view["GG2+ %"] >= min2) | gg_strong(view))]
        view = view.sort_values("iso" if sort_by == "Date" else sort_by,
                                ascending=(sort_by == "Date"))
        if top_n != "All":
            view = view.head(int(top_n))

        if view.empty:
            st.info("No strong matches for this period. Untick 'Strong only' "
                    "to see everything"
                    + (", or untick 'Reliable leagues only' in the sidebar"
                       if reliable else "")
                    + ". Skipping is reasonable.")
        else:
            st.dataframe(view[["Match", "GG2+ %", "GG %", "Team GG %", "Score",
                               "GG2+ result", "GG result", "Date", "Competition",
                               "Data", "Exp. goals"]],
                         hide_index=True, use_container_width=True,
                         column_config={"GG2+ %": CFG2, "GG %": CFG1})

        locked = sorted({r["locked"] for r in drows})
        st.caption(f"{len(df_d)} matches analysed. 🔒 Rated at {', '.join(locked)} "
                   "(UTC). A day's list locks on match day and then stays the same, "
                   "and only the scores update.")
        if preview_days:
            st.info("Days after today are a preview only and are not saved. They "
                    "lock on match day, so the picks use fresh team form.")
        if reliable and hidden:
            st.caption(f"{hidden} matches from smaller leagues or with weak data are "
                       "hidden because 'Reliable leagues only' is on (sidebar).")
        if df_d["rough"].any():
            st.caption("Some days were first opened after their matches, so those "
                       "chances are rough, not true pre-match numbers.")
        ok, msg = save_banner()
        (st.caption if ok else st.warning)(msg)

        entries = []
        save_pool = df_d[(df_d["pre"]) & (df_d["iso"] == TODAY_ISO)
                         & df_d["Data"].isin(["League files"] if reliable else REAL)]
        for _, r in save_pool.iterrows():
            tags = []
            if r["GG2+ %"] >= min2:
                tags.append("GG2+")
            ok_gg = r["GG %"] >= min1
            if agree and pd.notna(r["bt"]) and r["bt"] < 55:
                ok_gg = False
            if ok_gg:
                tags.append("GG")
            if tags:
                entries.append({
                    "key": f"Daily|{r['iso']}|{r['Match']}", "saved": TODAY_ISO,
                    "match_date": r["iso"], "source": "Daily",
                    "comp": r["Competition"], "home": r["Home"],
                    "away": r["Away"], "gg2": float(r["gg2"]),
                    "gg1": float(r["gg1"]), "picked": ", ".join(tags),
                    "ver": 2 if pd.notna(r["bt"]) else 1,
                    "data": r["Data"],
                    "hid": r["hid"], "score": r["Score"] or None})
        add_history(entries)

    with st.expander("Leagues checked"):
        if counts:
            names = {"espn": "ESPN", "tsdb": "TheSportsDB", "af": "API-Football"}
            st.dataframe(pd.DataFrame(
                [{"Competition": k[0], "Source": names.get(k[1], k[1]),
                  "Found": v[0], "Real data": v[1], "Weak/estimated": v[2]}
                 for k, v in sorted(counts.items())]),
                hide_index=True, use_container_width=True)
        else:
            st.write("No matches returned for these dates (international break "
                     "or off-season).")

# ======== Marathon ========
with tab_mar:
    st.markdown("Pick the **20 matches of the week with the highest chance**. "
                "The list is built once, saved, and kept aside.")
    wk = st.radio("Week", ["Next 7 days (from today)", "Next week (Mon–Sun)"],
                  horizontal=True)
    mk = st.radio("Market", ["GG", "GG2+"], horizontal=True, key="mar_mk")
    if wk.startswith("Next 7"):
        m_start = TODAY
    else:
        m_start = TODAY + ((7 - TODAY.weekday()) % 7 or 7) * ONE_DAY
    m_key = f"{m_start.strftime('%Y-%m-%d')}|{mk}"
    mar = load_marathon()
    entry = mar.get(m_key)
    fail_log = None

    if st.button("Rebuild this week's list (replaces the saved one)" if entry
                 else "Build this week's list", use_container_width=True):
        bar = st.progress(0.0, text="Starting...")
        top20, n_all, n_pool, note, log = build_marathon(m_start, 7, mk, bar)
        bar.empty()
        if top20:
            entry = {"created": time.strftime("%d %b %H:%M", time.gmtime()),
                     "market": mk, "reliable": reliable, "n_all": n_all,
                     "n_pool": n_pool, "note": note, "log": log, "rows": top20}
            mar[m_key] = entry
            save_marathon(mar)
        else:
            fail_log = log

    keys_sorted = sorted(mar.keys(), reverse=True)
    with st.expander("Earlier marathon lists"):
        if keys_sorted:
            pick = st.selectbox("Saved lists", keys_sorted, key="mar_pick")
            if st.button("Show this list"):
                entry = mar[pick]
                m_key = pick
                mk = entry.get("market", mk)
        else:
            st.write("None saved yet.")

    if fail_log is not None:
        st.error("Could not build a list: no match with enough data was found. "
                 "Here is what the app found each day:")
        st.dataframe(pd.DataFrame(fail_log), hide_index=True, use_container_width=True)
        st.caption("If every day shows 0 not started, the match sources did not "
                   "answer. Tap 'Reload match data' in the sidebar (the >> arrow, "
                   "top left) and try again. If days show matches but 0 rated, "
                   "untick 'Reliable leagues only' in the sidebar.")
    elif not entry:
        st.info("No list for this week yet. Tap **Build this week's list**. "
                "It can take a few minutes the first time.")
    else:
        mkey = "gg1" if entry["market"] == "GG" else "gg2"
        mdf = pd.DataFrame(entry["rows"])
        if mdf.empty:
            st.warning("This saved list is empty. Tap the build button to make a new one.")
        else:
            mdf["Chance %"] = [round(cal_pct(x, mkey), 1) for x in mdf[mkey]]
            lo = pd.Timestamp(mdf["iso"].min())
            hi = min(pd.Timestamp(mdf["iso"].max()) + ONE_DAY, TODAY)
            posts = []
            if lo <= TODAY:
                posts = [r for r in all_matches(lo.strftime("%Y-%m-%d"),
                                                hi.strftime("%Y-%m-%d"))
                         if r["state"] == "post" and r["score"]]
            mdf["Score"] = [score_for(h, a, posts) or ""
                            for h, a in zip(mdf["Home"], mdf["Away"])]
            kk = 1 if entry["market"] == "GG" else 2
            mdf["Result"] = [result_icon(s, kk) for s in mdf["Score"]]
            mdf = mdf.sort_values("Chance %", ascending=False)
            st.dataframe(mdf[["Match", "Date", "Chance %", "Score", "Result",
                              "Competition", "Data"]],
                         hide_index=True, use_container_width=True,
                         column_config={"Chance %": CFGM})
            done = mdf[mdf["Result"] != "–"]
            hits = int((done["Result"] == "✅").sum())
            c1, c2 = st.columns(2)
            c1.metric("Landed so far", f"{hits}/{len(done)}" if len(done) else "–")
            prob_all = float(np.prod(mdf["Chance %"] / 100))
            c2.metric("Chance all land", f"{prob_all * 100:.4f}%",
                      f"about 1 in {int(round(1 / prob_all)):,}" if prob_all > 0 else None,
                      delta_color="off")
            if entry.get("note"):
                st.info(entry["note"])
            st.caption(f"Built {entry['created']} UTC from {entry['n_all']} matches "
                       f"({entry['n_pool']} with enough data). "
                       "The 'chance all land' is the model's own number. "
                       "Expect a few of the 20 to miss, so an accumulator on all "
                       "20 almost never wins.")
            if entry.get("log"):
                with st.expander("How this list was built (day by day)"):
                    st.dataframe(pd.DataFrame(entry["log"]), hide_index=True,
                                 use_container_width=True)
        ok, msg = save_banner()
        (st.caption if ok else st.warning)(msg)

# ======== History ========
with tab_hist:
    ok, msg = save_banner()
    (st.success if ok else st.warning)(msg)

    hist = load_history()
    pending_h = [e for e in hist if not e.get("score")
                 and pd.Timestamp(e["match_date"]) <= TODAY]
    b1, b2 = st.columns(2)
    manual = b1.button("🔄 Re-check results", use_container_width=True)
    if pending_h and (manual or time.time() - st.session_state.get("last_auto", 0) > 600):
        with st.spinner("Checking results on all sources..."):
            n = check_results(hist)
            save_history(hist)
        st.session_state["last_auto"] = time.time()
        if manual:
            st.success(f"{n} new results found.")
        hist = load_history()

    if hist:
        hdf = pd.DataFrame(hist)
        if "comp" not in hdf.columns:
            hdf["comp"] = ""
        if "data" not in hdf.columns:
            hdf["data"] = ""
        hdf["comp"] = hdf["comp"].fillna("")
        hdf["data"] = [infer_data(r) for r in hdf.to_dict("records")]
        hdf["Match"] = hdf["home"] + " v " + hdf["away"]
        hdf["Score"] = hdf["score"].fillna("")
        hdf["GG2+ result"] = [result_icon(s, 2) for s in hdf["Score"]]
        hdf["GG result"] = [result_icon(s, 1) for s in hdf["Score"]]
        hdf["GG2+ %"] = [round(cal_pct(x, "gg2"), 1) for x in hdf["gg2"]]
        hdf["GG %"] = [round(cal_pct(x, "gg1"), 1) for x in hdf["gg1"]]
        hdf = hdf.sort_values(["match_date", "gg2"], ascending=[False, False])

        m1, m2 = st.columns(2)
        for col, mkt, rc in ((m1, "GG2+", "GG2+ result"), (m2, "GG", "GG result")):
            sub = hdf[hdf["picked"].str.contains(mkt, regex=False) & (hdf[rc] != "–")]
            hits = int((sub[rc] == "✅").sum())
            col.metric(f"{mkt} hit rate", f"{hits}/{len(sub)}" if len(sub) else "–",
                       f"{hits / len(sub) * 100:.0f}%" if len(sub) else None,
                       delta_color="off")

        t_picks, t_day, t_slips, t_perf = st.tabs(
            ["Picks", "By day", "Slips", "📊 Performance"])

        with t_picks:
            disp = hdf[hdf["picked"] != "—"].rename(
                columns={"match_date": "Date", "source": "From",
                         "picked": "Picked for", "data": "Data"})
            st.dataframe(
                disp[["Match", "GG2+ %", "GG %", "Score", "GG2+ result", "GG result",
                      "Date", "From", "Picked for", "Data"]],
                hide_index=True, use_container_width=True,
                column_config={"GG2+ %": CFG2, "GG %": CFG1})
            st.caption("Percentages here are the adjusted ones. Older picks are "
                       "re-adjusted with the current settings. Data marked "
                       "'(inferred)' is my best guess for picks saved before the "
                       "Data label existed.")
            b2.download_button("⬇️ Download", hdf.to_csv(index=False).encode(),
                               "gg_history.csv", "text/csv", use_container_width=True)

        with t_day:
            snap_all = load_snap()
            days = sorted(snap_all.keys(), reverse=True)
            if not days:
                st.info("No daily lists saved yet. Open Daily picks to save one.")
            else:
                dsel = st.selectbox("Day", days)
                ent = snap_all[dsel]
                dd = pd.DataFrame(ent["rows"])
                if dd.empty:
                    st.info("That day has no saved matches.")
                else:
                    dd["GG2+ %"] = [round(cal_pct(x, "gg2"), 1) for x in dd["gg2"]]
                    dd["GG %"] = [round(cal_pct(x, "gg1"), 1) for x in dd["gg1"]]
                    d_ts = pd.Timestamp(dsel)
                    posts_d = []
                    if d_ts <= TODAY:
                        posts_d = [r for r in all_matches(dsel, dsel)
                                   if r["state"] == "post" and r["score"]]
                    dd["Score"] = [score_for(h, a, posts_d) or ""
                                   for h, a in zip(dd["Home"], dd["Away"])]
                    dd["GG2+ result"] = [result_icon(s, 2) for s in dd["Score"]]
                    dd["GG result"] = [result_icon(s, 1) for s in dd["Score"]]
                    only_real = st.checkbox("Real data only", value=True, key="day_real")
                    if only_real:
                        dd = dd[dd["Data"].isin(REAL)]
                    dd = dd.sort_values("GG %", ascending=False).head(40)
                    st.dataframe(dd[["Match", "GG %", "GG2+ %", "Score", "GG result",
                                     "GG2+ result", "Competition", "Data"]],
                                 hide_index=True, use_container_width=True,
                                 column_config={"GG2+ %": CFG2, "GG %": CFG1})
                    st.caption(f"🔒 Rated at {ent['rows'][0].get('locked', '?')} (UTC). "
                               "This is the list as it was saved, with scores added.")

        with t_slips:
            sl = hdf[hdf["source"] == "Slip"]
            if sl.empty:
                st.info("No slips saved yet. Upload a slip in My slip.")
            else:
                sdays = sorted(sl["saved"].unique(), reverse=True)
                ssel = st.selectbox("Slip uploaded on", sdays)
                s2 = sl[sl["saved"] == ssel].sort_values("GG %", ascending=False)
                st.dataframe(
                    s2.rename(columns={"picked": "Picked for", "data": "Data"})[
                        ["Match", "GG %", "GG2+ %", "Score", "GG result",
                         "GG2+ result", "Picked for", "Data"]],
                    hide_index=True, use_container_width=True,
                    column_config={"GG2+ %": CFG2, "GG %": CFG1})
                st.caption("Every match from that slip. '—' means it was not one of "
                           "the best 7.")

        with t_perf:
            d_all = hdf[hdf["Score"] != ""].copy()
            sc = d_all["Score"].astype(str).str.split("-", expand=True)
            if sc.shape[1] >= 2:
                d_all["h"] = pd.to_numeric(sc[0], errors="coerce")
                d_all["a"] = pd.to_numeric(sc[1], errors="coerce")
            else:
                d_all["h"] = np.nan
                d_all["a"] = np.nan
            d_all = d_all.dropna(subset=["h", "a"])
            d_all["hit2"] = ((d_all["h"] >= 2) & (d_all["a"] >= 2)).astype(int)
            d_all["hit1"] = ((d_all["h"] >= 1) & (d_all["a"] >= 1)).astype(int)
            cmap = comp_lookup(load_snap())
            d_all["comp"] = [c if isinstance(c, str) and c else cmap.get((md, m), "Unknown")
                             for c, md, m in zip(d_all["comp"], d_all["match_date"],
                                                 d_all["Match"])]
            d_all["data_grp"] = d_all["data"].str.replace(" (inferred)", "", regex=False)
            d = d_all[~d_all["data_grp"].str.startswith(("Estimated", "Partial"))]

            st.caption(f"{len(d)} saved matches with real data and a final score. "
                       "'Predicted' is the raw model number, before adjusting. "
                       "Rows with fewer than about 30 matches are mostly luck.")
            if len(d) < 10:
                st.info("Not enough results yet. Come back once more matches "
                        "have been played and checked.")
            else:
                p1, p2, p3, p4 = st.tabs(["By chance", "Raise the minimum",
                                          "By league", "By data"])
                with p1:
                    st.markdown("**GG2+: does a higher chance really hit more?**")
                    st.dataframe(bin_table(d, "gg2", "hit2", GG2_EDGES, GG2_LABELS),
                                 hide_index=True, use_container_width=True)
                    st.markdown("**GG: does a higher chance really hit more?**")
                    st.dataframe(bin_table(d, "gg1", "hit1", GG1_EDGES, GG1_LABELS),
                                 hide_index=True, use_container_width=True)
                    st.caption("If the Hit rate is far below Predicted, the model is "
                               "over-confident in that range.")
                with p2:
                    st.markdown("**GG2+ if the minimum was higher**")
                    st.dataframe(cut_table(d, "gg2", "hit2", GG2_CUTS),
                                 hide_index=True, use_container_width=True)
                    st.markdown("**GG if the minimum was higher**")
                    st.dataframe(cut_table(d, "gg1", "hit1", GG1_CUTS),
                                 hide_index=True, use_container_width=True)
                    st.caption("A higher minimum keeps fewer picks. It only helps if "
                               "the hit rate rises clearly and enough picks remain.")
                with p3:
                    min_n = st.number_input("Hide leagues with fewer matches than",
                                            min_value=1, max_value=50, value=5)
                    g = d.groupby("comp").agg(
                        Matches=("hit1", "size"), GG2_hits=("hit2", "sum"),
                        GG_hits=("hit1", "sum")).reset_index()
                    g = g[g["Matches"] >= min_n]
                    g["GG2+ rate %"] = (g["GG2_hits"] / g["Matches"] * 100).round(1)
                    g["GG rate %"] = (g["GG_hits"] / g["Matches"] * 100).round(1)
                    g = g.rename(columns={"comp": "League"}).sort_values(
                        "Matches", ascending=False)
                    st.dataframe(g[["League", "Matches", "GG2_hits", "GG2+ rate %",
                                    "GG_hits", "GG rate %"]],
                                 hide_index=True, use_container_width=True)
                    st.caption("'Unknown' is older history saved before leagues were "
                               "recorded. 'Slip' is matches from your uploaded slips.")
                with p4:
                    g = d_all.groupby("data_grp").agg(
                        Matches=("hit1", "size"), GG2_hits=("hit2", "sum"),
                        GG_hits=("hit1", "sum"), Pred_GG=("gg1", "mean"),
                        Pred_GG2=("gg2", "mean")).reset_index()
                    g["GG rate %"] = (g["GG_hits"] / g["Matches"] * 100).round(1)
                    g["GG predicted %"] = g["Pred_GG"].round(1)
                    g["GG2+ rate %"] = (g["GG2_hits"] / g["Matches"] * 100).round(1)
                    g["GG2+ predicted %"] = g["Pred_GG2"].round(1)
                    g = g.rename(columns={"data_grp": "Data used"})
                    st.dataframe(g[["Data used", "Matches", "GG rate %",
                                    "GG predicted %", "GG2+ rate %",
                                    "GG2+ predicted %"]],
                                 hide_index=True, use_container_width=True)
                    st.caption("League files = rated from full seasons of results. "
                               "Live results = from each team's last ~12 games. "
                               "Partial and Estimated have little or no team data. "
                               "'Not recorded' is older history from before this "
                               "label existed.")
    else:
        st.info("Nothing saved yet. Slip analyses and strong daily picks are "
                "saved here automatically.")

    with st.expander("☁️ Backup (GitHub)", expanded=not GH_ON):
        gs = _store()
        names_seen = secret_names()
        if GH_ON:
            st.write(f"Saving to the '{GH_BRANCH}' branch of {GH_REPO}.")
            if not GH_TOKEN.startswith(("github_pat_", "ghp_", "gho_", "ghs_")):
                st.warning("The token does not look like a GitHub token (it should "
                           "start with github_pat_). Check it in Secrets.")
            if gs["last"]:
                st.write(f"Last saved: {gs['last']}")
            if gs["err"]:
                st.warning(gs["err"])
            t1, t2, t3 = st.columns(3)
            if t1.button("Test connection", use_container_width=True):
                with st.spinner("Testing..."):
                    st.info(gh_test())
            if t2.button("Load from GitHub", use_container_width=True):
                with st.spinner("Loading..."):
                    st.info(sync_from_github())
            if t3.button("Save now", use_container_width=True):
                with st.spinner("Saving..."):
                    save_history(load_history())
                    save_snap(load_snap())
                    save_marathon(load_marathon())
                st.info(save_banner()[1])
        else:
            st.write("**GitHub backup is OFF: the app cannot see GITHUB_TOKEN.**")
            if names_seen:
                st.write("Secrets the app can see (names only): " + ", ".join(names_seen))
                st.write("If GITHUB_TOKEN is not in that list, the name is spelled "
                         "differently. It must be exactly GITHUB_TOKEN.")
            else:
                st.write("The app can see no Secrets at all. Either nothing is saved "
                         "in Secrets yet, or the text has a typo. Each line must look "
                         "exactly like NAME = \"value\" with straight quotes.")
            st.write("**Fix:** open your app, tap Manage app → ⋮ → Settings → "
                     "Secrets, paste these two lines with your own token, and tap Save:")
            st.code('GITHUB_TOKEN = "github_pat_paste-your-token-here"\n'
                    'GITHUB_REPO = "TWENTY2-22/gg2plus-predictor"', language="toml")
            st.caption("No token yet? Create one at "
                       "github.com/settings/personal-access-tokens/new. Choose "
                       "'Only select repositories' → gg2plus-predictor, and set "
                       "Contents to Read and write. Never put the token in app.py.")

    with st.expander("Restore saved history"):
        up_h = st.file_uploader("Upload a downloaded history file (.csv)",
                                type=["csv"], key="hist_up")
        if up_h is not None:
            try:
                old = pd.read_csv(up_h)
                recs = []
                for _, r in old.iterrows():
                    recs.append({
                        "key": str(r["key"]), "saved": str(r["saved"]),
                        "match_date": str(r["match_date"]), "source": str(r["source"]),
                        "comp": ("" if "comp" not in old.columns or pd.isna(r.get("comp"))
                                 else str(r["comp"])),
                        "data": ("" if "data" not in old.columns or pd.isna(r.get("data"))
                                 else str(r["data"])),
                        "ver": (1 if "ver" not in old.columns or pd.isna(r.get("ver"))
                                else int(r["ver"])),
                        "home": str(r["home"]), "away": str(r["away"]),
                        "gg2": float(r["gg2"]), "gg1": float(r["gg1"]),
                        "picked": str(r["picked"]),
                        "hid": "" if pd.isna(r.get("hid")) else str(r["hid"]),
                        "score": None if pd.isna(r.get("score")) else str(r["score"])})
                add_history(recs)
                st.success(f"{len(recs)} rows restored. Reload the page to see them.")
            except Exception:
                st.error("That file could not be read.")
    st.caption("Without the GitHub backup, history and locked daily picks are cleared "
               "whenever the app restarts, so download the history regularly.")

# ======== Backtest ========
with tab_bt:
    st.markdown("**How good can the model really be?** This replays thousands of past "
                "matches from your data files in date order. Each match is rated using "
                "only the games played **before** it, then compared with what happened. "
                "It is a fair test, because the model never sees the result first.")
    if st.button("Run backtest", use_container_width=True):
        with st.spinner("Replaying past matches (about a minute)..."):
            st.session_state["bt_df"] = run_backtest()
            st.session_state["bt_done"] = True
    if st.session_state.get("bt_done"):
        bdf = st.session_state.get("bt_df")
        if bdf is None or bdf.empty:
            st.warning("The data files have no dates, so the backtest could not run.")
        else:
            n = len(bdf)
            c1, c2, c3 = st.columns(3)
            c1.metric("Matches tested", f"{n:,}")
            c2.metric("GG in all matches", f"{bdf['y1'].mean() * 100:.1f}%")
            c3.metric("GG2+ in all matches", f"{bdf['y2'].mean() * 100:.1f}%")

            st.markdown("**GG: hit rate of the top picks, by method**")
            rows = []
            for frac in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
                m = max(int(n * frac), 1)
                r = {"Top share of matches": f"{int(frac * 100)}%", "Picks": m}
                for name, colname in (("Goals model only", "p1"),
                                      ("Team GG habit only", "bt"),
                                      ("Blend (used now)", "bl")):
                    top = bdf.sort_values(colname, ascending=False).head(m)
                    r[name] = round(float(top["y1"].mean()) * 100, 1)
                rows.append(r)
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption("Read across a row: it is the hit rate if you only took that "
                       "share of matches, ranked by each method. If 'Blend' is higher "
                       "than 'Goals model only', the new method helps. The top "
                       "few percent are the strongest picks, but are also a small "
                       "sample, so they swing more.")

            st.markdown("**GG: hit rate by blended chance (raw numbers)**")
            bb = bin_table(bdf, "bl", "y1", [0, 45, 50, 55, 60, 65, 101],
                           ["<45", "45-50", "50-55", "55-60", "60-65", "65+"])
            st.dataframe(bb, hide_index=True, use_container_width=True)

            st.markdown("**GG2+: hit rate by chance (goals model)**")
            b2_ = bin_table(bdf, "p2", "y2", [0, 8, 12, 16, 20, 25, 101],
                            ["<8", "8-12", "12-16", "16-20", "20-25", "25+"])
            st.dataframe(b2_, hide_index=True, use_container_width=True)
            st.caption("This is the honest ceiling. Whatever hit rate the best rows "
                       "show here is roughly what to expect from the top picks, "
                       "before luck. It only covers leagues in your data files, "
                       "and no odds are used.")

with st.expander("How it works"):
    st.markdown("""
**GG2+** means both teams score at least 2 goals each. **GG** means both teams
score at least 1. The app estimates each team's goals from past results with a
Poisson model. For GG it also looks at how often each team's matches had both teams
scoring, and blends the two. The raw numbers are over-confident, so the percentages
you see are pulled toward the real average (and tuned from your own History once
it has 40+ finished picks). Matches and results come from every league ESPN lists,
plus TheSportsDB and, if a key is added, API-Football. Every match gets a Data label
showing how much real team data was behind it. A day's picks lock on match day.
These are chances, not guarantees.
""")
