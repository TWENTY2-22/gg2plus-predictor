import base64
import difflib
import json
import os
import re
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Leagues", page_icon="🌍", layout="centered")

HEADERS = {"User-Agent": "Mozilla/5.0"}
ONE_DAY = pd.Timedelta(days=1)
DB_PATH = os.path.join(tempfile.gettempdir(), "gg_league_db.json")
PK_PATH = os.path.join(tempfile.gettempdir(), "gg_league_picks.json")
KEEP_DAYS = 200
BUILD_DAYS = 150
TSDB_DAYS = 60
MIN_LEAGUE_MATCHES = 40
MIN_TEAM_GAMES = 5
GOAL_LEAGUES = 50
BUCKET = int(time.time() // 21600)
ODDS_BASE = "https://api.the-odds-api.com/v4"

AFRICA_CODES = [
    "rsa.1", "rsa.2", "rsa.nedbank", "rsa.telkom", "nga.1", "gha.1", "ken.1",
    "uga.1", "zam.1", "zim.1", "egy.1", "mar.1", "tun.1", "alg.1", "tan.1",
    "cmr.1", "sen.1", "civ.1", "eth.1", "rwa.1", "mli.1", "ang.1", "bot.1",
    "nam.1", "mwi.1", "caf.champions", "caf.confed", "caf.championship",
    "caf.cosafa", "caf.nations",
]
OTHER_CODES = [
    "eng.1", "eng.2", "eng.3", "eng.4", "eng.5", "sco.1", "sco.2", "ger.1",
    "ger.2", "ita.1", "ita.2", "esp.1", "esp.2", "fra.1", "fra.2", "ned.1",
    "bel.1", "por.1", "tur.1", "gre.1", "bra.1", "usa.1", "swe.1", "nor.1",
    "den.1", "sui.1", "aut.1", "pol.1", "rou.1", "rus.1", "fin.1", "irl.1",
    "arg.1", "mex.1", "jpn.1", "chn.1", "kor.1", "aus.1", "ind.1", "idn.1",
    "tha.1", "mys.1", "sgp.1", "qat.1", "ksa.1", "uae.1", "col.1", "chi.1",
    "uru.1", "per.1", "ecu.1", "par.1", "bol.1", "ven.1", "cro.1", "cze.1",
    "hun.1", "ukr.1", "ser.1", "bul.1", "svk.1", "slo.1", "nir.1", "wal.1",
    "isl.1", "cyp.1", "isr.1", "ned.2", "ger.3", "por.2", "tur.2", "bel.2",
    "sco.3", "esp.3", "ita.3", "fra.3", "usa.nwsl", "eng.w.1", "esp.w.1",
    "ger.w.1", "fra.w.1", "ita.w.1", "uefa.champions", "uefa.europa",
    "uefa.europa.conf", "eng.fa", "eng.league_cup", "esp.copa_del_rey",
    "ger.dfb_pokal", "ita.coppa_italia", "fra.coupe_de_france",
]
AFRICA_PREFIX = {"rsa", "nga", "gha", "ken", "uga", "zam", "zim", "egy", "mar", "tun",
                 "alg", "tan", "cmr", "sen", "civ", "eth", "rwa", "mli", "ang", "bot",
                 "nam", "mwi", "caf"}
AFRICA_WORDS = ("caf ", "african", "south afric", "nigeri", "ghana", "keny", "ugand",
                "zambi", "zimbab", "egypt", "morocc", "alger", "tunis", "camero",
                "senegal", "ivor", "ethiop", "tanzan", "rwand", "angol", "botswan",
                "malawi", "namib")


def is_africa(slug, name=""):
    if slug.split(".")[0] in AFRICA_PREFIX:
        return True
    n = str(name).lower()
    return any(w in n for w in AFRICA_WORDS)


# ---------------- Secrets and GitHub storage ----------------
def _clean_secret(v):
    return str(v).strip().strip('"').strip("'").strip()


def _secret(name, default=""):
    try:
        return _clean_secret(st.secrets[name])
    except Exception:
        pass
    try:
        want = name.lower()
        for k in st.secrets.keys():
            if str(k).strip().lower() == want:
                return _clean_secret(st.secrets[k])
    except Exception:
        pass
    return default


GH_TOKEN = _secret("GITHUB_TOKEN", "")
GH_REPO = _secret("GITHUB_REPO", "TWENTY2-22/gg2plus-predictor") or "TWENTY2-22/gg2plus-predictor"
GH_BRANCH = _secret("GITHUB_BRANCH", "data") or "data"
GH_ON = bool(GH_TOKEN)
# TheSportsDB public test key is now "123" (old free key "3" is permanently disabled)
SDB_KEY = _secret("SPORTSDB_KEY", "123") or "123"
ODDS_KEY = _secret("ODDS_API_KEY", "")


def _gh(method, path="", accept="application/vnd.github+json", **kw):
    url = f"https://api.github.com/repos/{GH_REPO}" + (f"/{path}" if path else "")
    headers = {"Authorization": f"Bearer {GH_TOKEN}", "Accept": accept,
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "gg-predictor"}
    return requests.request(method, url, headers=headers, timeout=60, **kw)


def gh_read(name):
    """Returns (object, sha, ok)."""
    try:
        r = _gh("GET", f"contents/data/{name}", params={"ref": GH_BRANCH})
        if r.status_code == 404:
            return None, None, True
        if r.status_code != 200:
            return None, None, False
        d = r.json()
        sha = d.get("sha")
        if d.get("content"):
            raw = base64.b64decode(d["content"])
        else:
            r2 = _gh("GET", f"contents/data/{name}", params={"ref": GH_BRANCH},
                     accept="application/vnd.github.raw+json")
            if r2.status_code != 200:
                return None, sha, False
            raw = r2.content
        return json.loads(raw), sha, True
    except Exception:
        return None, None, False


def gh_branch_ready():
    try:
        r = _gh("GET", f"branches/{GH_BRANCH}")
        if r.status_code == 200:
            return True
        if r.status_code == 404:
            repo = _gh("GET").json()
            base = repo.get("default_branch", "main")
            ref = _gh("GET", f"git/ref/heads/{base}").json()
            c = _gh("POST", "git/refs", json={"ref": f"refs/heads/{GH_BRANCH}",
                                              "sha": ref["object"]["sha"]})
            return c.status_code in (200, 201)
    except Exception:
        pass
    return False


def gh_write(name, obj):
    """Returns (ok, message)."""
    if not GH_ON:
        return False, "No GITHUB_TOKEN in Secrets, so this is saved only until the app restarts."
    if not gh_branch_ready():
        return False, "Could not open the GitHub data branch."
    text = base64.b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode()
    for _ in range(2):
        _, sha, ok = gh_read(name)
        if not ok:
            return False, "Could not read GitHub, so nothing was overwritten."
        body = {"message": f"update {name}", "content": text, "branch": GH_BRANCH}
        if sha:
            body["sha"] = sha
        try:
            r = _gh("PUT", f"contents/data/{name}", json=body)
        except Exception as e:
            return False, f"Could not save to GitHub ({type(e).__name__})."
        if r.status_code in (200, 201):
            return True, "Saved to GitHub."
        if r.status_code in (409, 422):
            continue
        return False, f"GitHub error {r.status_code}."
    return False, "GitHub save conflict. Try again."


def _local_read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _local_write(path, data):
    try:
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))
    except Exception:
        pass


def load_db():
    got = _local_read(DB_PATH)
    if got is None and GH_ON:
        obj, _, ok = gh_read("league_db.json")
        if ok and obj:
            got = obj
            _local_write(DB_PATH, obj)
    return got or {"updated": "", "leagues": {}}


def save_db(db):
    _local_write(DB_PATH, db)
    return gh_write("league_db.json", db)


def load_picks():
    got = _local_read(PK_PATH)
    if got is not None:
        return got, True
    if GH_ON:
        obj, _, ok = gh_read("league_picks.json")
        if ok:
            _local_write(PK_PATH, obj or [])
            return obj or [], True
        return [], False
    return [], True


def save_picks(p):
    _local_write(PK_PATH, p)
    gh_write("league_picks.json", p)


# ---------------- Name helpers ----------------
@lru_cache(maxsize=200000)
def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\b(fc|afc|sc|cf|ac|fk|sk|club|women|wfc)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=200000)
def same(a, b):
    x, y = norm(a), norm(b)
    if not x or not y:
        return False
    if x == y:
        return True
    if min(len(x), len(y)) >= 4 and (x in y or y in x):
        return True
    return difflib.SequenceMatcher(None, x, y).ratio() >= 0.85


def _score(x):
    if isinstance(x, dict):
        x = x.get("value", x.get("displayValue"))
    try:
        return float(x)
    except Exception:
        return None


# ---------------- Source 1: ESPN ----------------
@lru_cache(maxsize=None)
def all_slugs(bucket):
    slugs = set(AFRICA_CODES) | set(OTHER_CODES)
    try:
        page = 1
        while page <= 12:
            data = requests.get(
                "https://sports.core.api.espn.com/v2/sports/soccer/leagues",
                params={"limit": 1000, "page": page}, timeout=20, headers=HEADERS).json()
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


def fetch_window(slug, d0, d1, states=("post",)):
    """Matches of one ESPN league between two dates. Returns (league name, rows).

    ESPN rejects multi-day ranges (HTTP 400). Request each month as YYYYMM.
    """
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
    d0 = pd.Timestamp(d0).normalize()
    d1 = pd.Timestamp(d1).normalize()
    months = []
    d = d0.replace(day=1)
    while d <= d1:
        months.append(d.strftime("%Y%m"))
        d = (d + pd.DateOffset(months=1)).replace(day=1)

    name = None
    rows = []
    seen = set()
    last_err = None
    for ym in months:
        try:
            r = requests.get(url, params={"dates": ym, "limit": 500},
                             timeout=15, headers=HEADERS)
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}"
                continue
            data = r.json()
        except Exception as e:
            last_err = type(e).__name__
            continue
        if name is None:
            try:
                name = str(data["leagues"][0]["name"])
            except Exception:
                pass
        for e in data.get("events") or []:
            try:
                state = e["status"]["type"]["state"]
                if state not in states:
                    continue
                comp = e["competitions"][0]["competitors"]
                home = next(c for c in comp if c["homeAway"] == "home")
                away = next(c for c in comp if c["homeAway"] == "away")
                date = (pd.to_datetime(e["date"], utc=True)
                        .tz_convert(None).strftime("%Y-%m-%d"))
                if date < d0.strftime("%Y-%m-%d") or date > d1.strftime("%Y-%m-%d"):
                    continue
                key = (date, home["team"]["displayName"], away["team"]["displayName"])
                if key in seen:
                    continue
                seen.add(key)
                hs = _score(home.get("score"))
                as_ = _score(away.get("score"))
                rows.append((date, home["team"]["displayName"],
                             away["team"]["displayName"], hs, as_))
            except Exception:
                continue
    if not rows and last_err:
        st.session_state.setdefault("fetch_errs", {})[slug] = last_err
    return name, rows


def update_db(db, days, bar=None):
    today = pd.Timestamp.today().normalize()
    d0 = today - days * ONE_DAY
    months = []
    d = d0.replace(day=1)
    while d <= today:
        months.append(d.strftime("%Y%m"))
        d = (d + pd.DateOffset(months=1)).replace(day=1)

    slugs = all_slugs(BUCKET)
    jobs = [(s, m) for s in slugs for m in months]
    leagues = db.setdefault("leagues", {})
    st.session_state["fetch_errs"] = {}

    def run(job):
        s, ym = job
        y, m = int(ym[:4]), int(ym[4:])
        c0 = pd.Timestamp(year=y, month=m, day=1)
        c1 = c0 + pd.DateOffset(months=1) - ONE_DAY
        c0 = max(c0, d0)
        c1 = min(c1, today)
        return s, fetch_window(s, c0, c1, ("post",))

    done = 0
    with ThreadPoolExecutor(12) as ex:
        for s, (name, rows) in ex.map(run, jobs):
            done += 1
            if bar is not None and done % 20 == 0:
                bar.progress(min(done / max(len(jobs), 1), 1.0),
                             text=f"Reading leagues... {done} of {len(jobs)}")
            if not rows:
                continue
            L = leagues.setdefault(s, {"name": name or s, "m": []})
            if name:
                L["name"] = name
            seen = {(m[0], m[1], m[2]) for m in L["m"]}
            for dt, h, a, hs, as_ in rows:
                if hs is None or as_ is None or (dt, h, a) in seen:
                    continue
                seen.add((dt, h, a))
                L["m"].append([dt, h, a, int(hs), int(as_)])

    cutoff = (today - KEEP_DAYS * ONE_DAY).strftime("%Y-%m-%d")
    for s in list(leagues):
        leagues[s]["m"] = [m for m in leagues[s]["m"] if m[0] >= cutoff]
        if not leagues[s]["m"]:
            del leagues[s]
    db["updated"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
    return db


# ---------------- Source 2: TheSportsDB (broader leagues) ----------------
FIN = {"match finished", "ft", "aet", "pen", "finished", "after extra time",
       "after penalties"}


def tsdb_parse(e):
    """(slug, league, date, home, away, home goals, away goals, state) or None."""
    try:
        lid = str(e.get("idLeague") or "")
        if not lid:
            return None
        status = str(e.get("strStatus") or "").strip().lower()
        hs, as_ = e.get("intHomeScore"), e.get("intAwayScore")
        has = hs not in (None, "") and as_ not in (None, "")
        if has and (status in FIN or "finish" in status):
            state, hs, as_ = "post", int(float(hs)), int(float(as_))
        elif not has and (status in ("", "not started", "ns", "tbd")
                          or "not started" in status):
            state, hs, as_ = "pre", None, None
        else:
            return None
        return (f"tsdb.{lid}", str(e.get("strLeague") or lid), str(e["dateEvent"]),
                str(e["strHomeTeam"]), str(e["strAwayTeam"]), hs, as_, state)
    except Exception:
        return None


def tsdb_fetch_day(iso):
    try:
        r = requests.get(
            f"https://www.thesportsdb.com/api/v1/json/{SDB_KEY}/eventsday.php",
            params={"d": iso, "s": "Soccer"}, timeout=25, headers=HEADERS)
        if r.status_code != 200 or not r.text or not r.text.strip():
            return []
        data = r.json() or {}
    except Exception:
        return []
    return data.get("events") or []


@st.cache_data(ttl=600, show_spinner=False)
def tsdb_day(iso):
    return tsdb_fetch_day(iso)


def update_tsdb(db, days, bar=None, only_existing=False):
    """Adds leagues that ESPN lacks. Returns (db, number of new leagues)."""
    leagues = db.setdefault("leagues", {})
    today = pd.Timestamp.today().normalize()
    found = {}
    n = days + 1
    for i in range(n):
        d = today - (days - i) * ONE_DAY
        if bar is not None:
            bar.progress((i + 1) / n, text=f"TheSportsDB: day {i + 1} of {n} (slow on purpose)...")
        for e in tsdb_fetch_day(d.strftime("%Y-%m-%d")):
            p = tsdb_parse(e)
            if p and p[7] == "post":
                f = found.setdefault(p[0], {"name": p[1], "m": []})
                f["m"].append([p[2], p[3], p[4], p[5], p[6]])
        time.sleep(2.2)          # free/test key is rate-limited
    espn_teams = set()
    for s, L in leagues.items():
        if s.startswith("tsdb."):
            continue
        for m in L["m"]:
            espn_teams.add(norm(m[1]))
            espn_teams.add(norm(m[2]))
    added = 0
    for slug, f in found.items():
        if only_existing and slug not in leagues:
            continue
        if slug not in leagues:
            teams = {norm(m[1]) for m in f["m"]} | {norm(m[2]) for m in f["m"]}
            if teams and len(teams & espn_teams) / len(teams) >= 0.5:
                continue            # a league ESPN already covers
            leagues[slug] = {"name": f["name"], "m": [], "src": "tsdb"}
            added += 1
        L = leagues[slug]
        seen = {(m[0], m[1], m[2]) for m in L["m"]}
        for m in f["m"]:
            if (m[0], m[1], m[2]) in seen:
                continue
            seen.add((m[0], m[1], m[2]))
            L["m"].append(m)
    db["tsdb"] = True
    db["updated"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
    return db, added


# ---------------- Ratings from the saved history ----------------
def build_ratings(db):
    out = {}
    for slug, L in db.get("leagues", {}).items():
        m = L["m"]
        if len(m) < MIN_LEAGUE_MATCHES:
            continue
        df = pd.DataFrame(m, columns=["d", "h", "a", "hg", "ag"])
        avg_h, avg_a = float(df.hg.mean()), float(df.ag.mean())
        avg_all = (avg_h + avg_a) / 2
        if avg_all <= 0:
            continue
        both = ((df.hg >= 1) & (df.ag >= 1)).astype(int)
        lg_b = float(both.mean())
        home = pd.DataFrame({"t": df.h, "gf": df.hg, "ga": df.ag, "b": both})
        away = pd.DataFrame({"t": df.a, "gf": df.ag, "ga": df.hg, "b": both})
        g = pd.concat([home, away]).groupby("t").agg(
            n=("gf", "size"), gf=("gf", "sum"), ga=("ga", "sum"), b=("b", "sum"))
        k, k2 = 5, 6
        att = (g.gf + k * avg_all) / (g.n + k) / avg_all
        dfn = (g.ga + k * avg_all) / (g.n + k) / avg_all
        bt = (g.b + k2 * lg_b) / (g.n + k2)
        teams = {t: (float(att[t]), float(dfn[t]), int(g.n[t]), float(bt[t]))
                 for t in g.index}
        out[slug] = {"name": L["name"], "avg_h": avg_h, "avg_a": avg_a,
                     "teams": teams, "n": len(m),
                     "keys": {norm(t): t for t in teams}}
    return out


def find_team(R, name):
    if name in R["teams"]:
        return R["teams"][name]
    k = norm(name)
    if k in R["keys"]:
        return R["teams"][R["keys"][k]]
    best = difflib.get_close_matches(k, list(R["keys"]), n=1, cutoff=0.85)
    return R["teams"][R["keys"][best[0]]] if best else None


def rate(R, h, a):
    th, ta = find_team(R, h), find_team(R, a)
    if not th or not ta or th[2] < MIN_TEAM_GAMES or ta[2] < MIN_TEAM_GAMES:
        return None
    lh = float(np.clip(th[0] * ta[1] * R["avg_h"], 0.35, 3.0))
    la = float(np.clip(ta[0] * th[1] * R["avg_a"], 0.25, 2.6))
    eh, ea = np.exp(-lh), np.exp(-la)
    p1 = (1 - eh) * (1 - ea) * 100
    p2 = (1 - eh * (1 + lh)) * (1 - ea * (1 + la)) * 100
    bt = (th[3] + ta[3]) / 2 * 100
    gg = float(np.clip(26.0 + 0.5 * (0.5 * p1 + 0.5 * bt), 1, 72))
    gg2 = float(np.clip(6.5 + 0.5 * p2, 1, 40))
    return {"lh": lh, "la": la, "bt": bt, "gg": gg, "gg2": gg2,
            "games": min(th[2], ta[2])}


@st.cache_data(ttl=600, show_spinner=False)
def load_pre(slugs, d0, d1):
    s0, s1 = pd.Timestamp(d0), pd.Timestamp(d1)

    def run(slug):
        name, rows = fetch_window(slug, s0, s1, ("pre",))
        return slug, name, rows

    out = []
    with ThreadPoolExecutor(12) as ex:
        for slug, name, rows in ex.map(run, slugs):
            for r in rows:
                out.append((slug, name or slug, r[0], r[1], r[2]))
    return out


def tsdb_pre(rated_slugs, d0, d1):
    out = []
    for d in pd.date_range(pd.Timestamp(d0), pd.Timestamp(d1)):
        for e in tsdb_day(d.strftime("%Y-%m-%d")):
            p = tsdb_parse(e)
            if p and p[7] == "pre" and p[0] in rated_slugs:
                out.append((p[0], p[1], p[2], p[3], p[4]))
    return out


# ---------------- Bookmaker odds (The Odds API) ----------------
@st.cache_resource
def odds_store():
    return {}


@st.cache_data(ttl=1800, show_spinner=False)
def odds_event_list(key):
    """Upcoming soccer events with their ids. These calls are free."""
    try:
        r = requests.get(f"{ODDS_BASE}/sports", params={"apiKey": key},
                         timeout=20, headers=HEADERS)
    except Exception:
        return None, 0
    if r.status_code != 200:
        return None, r.status_code
    keys = [s["key"] for s in r.json()
            if str(s.get("key", "")).startswith("soccer") and s.get("active")]

    def one(k):
        try:
            rr = requests.get(f"{ODDS_BASE}/sports/{k}/events", params={"apiKey": key},
                              timeout=20, headers=HEADERS)
            return k, (rr.json() if rr.status_code == 200 else [])
        except Exception:
            return k, []

    out = []
    with ThreadPoolExecutor(6) as ex:
        for k, evs in ex.map(one, keys):
            for e in evs or []:
                try:
                    out.append({"sport": k, "id": e["id"], "home": e["home_team"],
                                "away": e["away_team"],
                                "date": pd.to_datetime(e["commence_time"], utc=True)
                                .tz_convert(None).strftime("%Y-%m-%d")})
                except Exception:
                    continue
    return out, 200


def find_event(evs, home, away, date):
    d = pd.Timestamp(date)
    for e in evs:
        if abs((pd.Timestamp(e["date"]) - d).days) > 1:
            continue
        if same(home, e["home"]) and same(away, e["away"]):
            return e
    return None


def fetch_btts(sport, event_id):
    """Costs 1 credit. Returns (result or None, credits left, status)."""
    try:
        r = requests.get(
            f"{ODDS_BASE}/sports/{sport}/events/{event_id}/odds",
            params={"apiKey": ODDS_KEY, "regions": "eu", "markets": "btts",
                    "oddsFormat": "decimal"}, timeout=25, headers=HEADERS)
    except Exception:
        return None, None, 0
    left = r.headers.get("x-requests-remaining")
    if r.status_code != 200:
        return None, left, r.status_code
    probs, best = [], 0.0
    for b in r.json().get("bookmakers") or []:
        for m in b.get("markets") or []:
            if m.get("key") != "btts":
                continue
            y = n = None
            for o in m.get("outcomes") or []:
                nm = str(o.get("name", "")).lower()
                if nm == "yes":
                    y = o.get("price")
                elif nm == "no":
                    n = o.get("price")
            try:
                if y and n and float(y) > 1 and float(n) > 1:
                    py, pn = 1 / float(y), 1 / float(n)
                    probs.append(py / (py + pn))
                    best = max(best, float(y))
            except Exception:
                continue
    if not probs:
        return {"mkt": None, "best": None, "books": 0}, left, 200
    return {"mkt": float(np.median(probs) * 100), "best": best,
            "books": len(probs)}, left, 200


# ---------------- Page ----------------
st.title("🌍 Leagues and odds")
st.caption("Saved match history for every league ESPN lists, plus extra leagues from "
           "TheSportsDB, with a bookmaker odds check on the top picks.")

db = load_db()
c1, c2 = st.columns(2)
b_build = c1.button("Build league history (first time: 3-5 min)", use_container_width=True)
b_upd = c2.button("Update (last 7 days)", use_container_width=True)
b_more = st.button("Add more leagues from TheSportsDB (3-4 min)", use_container_width=True)
msg_box = st.empty()

if b_build or b_upd:
    bar = st.progress(0.0, text="Starting...")
    db = update_db(db, BUILD_DAYS if b_build else 7, bar)
    if b_upd and db.get("tsdb"):
        db, _ = update_tsdb(db, 7, None, only_existing=True)
    bar.empty()
    ok, msg = save_db(db)
    if ok:
        msg_box.success("League history updated. " + msg)
    else:
        msg_box.warning("League history updated here. " + msg)
elif b_more:
    if not db.get("leagues"):
        msg_box.warning("Tap 'Build league history' first, so duplicates of ESPN "
                        "leagues can be filtered out.")
    else:
        bar = st.progress(0.0, text="Starting...")
        db, added = update_tsdb(db, TSDB_DAYS, bar)
        bar.empty()
        ok, msg = save_db(db)
        text = f"{added} new leagues found. " + msg
        if ok:
            msg_box.success(text)
        else:
            msg_box.warning(text)

leagues = db.get("leagues", {})
ratings = build_ratings(db)

if leagues and db.get("updated") and not (b_build or b_upd or b_more) \
        and not st.session_state.get("auto_done"):
    try:
        age = (pd.Timestamp.utcnow().tz_localize(None) - pd.Timestamp(db["updated"])
               ) / pd.Timedelta(hours=1)
    except Exception:
        age = 0
    st.session_state["auto_done"] = True
    if age > 24:
        with st.spinner("Adding the last few days of results..."):
            db = update_db(db, 7)
            if db.get("tsdb"):
                db, _ = update_tsdb(db, 7, None, only_existing=True)
            save_db(db)
        leagues = db.get("leagues", {})
        ratings = build_ratings(db)

n_use = len(ratings)
n_tsdb = sum(1 for s in ratings if s.startswith("tsdb."))
total_matches = sum(len(L["m"]) for L in leagues.values())

m1, m2, m3 = st.columns(3)
m1.metric("Leagues rated", n_use, f"goal {GOAL_LEAGUES}", delta_color="off")
m2.metric("Leagues saved", len(leagues))
m3.metric("Matches saved", f"{total_matches:,}")

# ---- Fetch debug (helps if counts stay at 0) ----
with st.expander("Fetch debug (if leagues stay at 0)"):
    errs = st.session_state.get("fetch_errs") or {}
    st.write(f"GitHub backup: {'on' if GH_ON else 'off'} · "
             f"DB path: `{DB_PATH}` · leagues in memory: {len(leagues)}")
    if errs:
        st.warning(f"{len(errs)} slugs had fetch errors (sample):")
        st.json(dict(list(errs.items())[:15]))
    else:
        st.caption("No fetch errors recorded this session. "
                   "If counts are still 0, click Build again and leave the tab open.")
    if st.button("Probe eng.1 (last 30 days)"):
        n, rows = fetch_window(
            "eng.1",
            pd.Timestamp.today() - 30 * ONE_DAY,
            pd.Timestamp.today(),
            ("post",),
        )
        st.write(f"League name: {n} · finished matches: {len(rows)}")
        if rows:
            st.dataframe(
                pd.DataFrame(rows[:10], columns=["date", "home", "away", "hg", "ag"]),
                hide_index=True,
            )

if not leagues:
    st.info("Nothing saved yet. Tap **Build league history** and keep this page open "
            "until it finishes.")
else:
    if n_use >= GOAL_LEAGUES:
        st.success(f"✅ {n_use} leagues have enough saved history to be rated "
                   f"({MIN_LEAGUE_MATCHES}+ matches each), {n_tsdb} of them from TheSportsDB.")
    else:
        st.warning(f"{n_use} of {GOAL_LEAGUES} leagues are rated so far. Leagues in "
                   "their off-season, or ones with few results, need more matches. "
                   "Try 'Add more leagues from TheSportsDB'.")
    st.caption(f"Last updated {db.get('updated', '?')} UTC. "
               + ("Saved to GitHub." if GH_ON else "No GitHub backup, so it is lost on restart."))
    with st.expander("All saved leagues"):
        rows = []
        for s, L in sorted(leagues.items(), key=lambda kv: -len(kv[1]["m"])):
            rows.append({"League": L["name"], "Code": s,
                         "Source": "TheSportsDB" if s.startswith("tsdb.") else "ESPN",
                         "Matches": len(L["m"]),
                         "Rated": "✅" if s in ratings else "needs more"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# ---------------- Picks ----------------
st.markdown("---")
st.subheader("Picks from the saved leagues")
if not ratings:
    st.info("Picks appear once at least one league is rated.")
else:
    period = st.selectbox(
        "Period",
        ["Yesterday", "Today", "Tomorrow", "Next 3 days"],
        index=1,
    )
    agree = st.checkbox("Both signals must agree", value=True)
    min_gg = st.slider("GG is strong from (%)", 40, 75, 55)
    today = pd.Timestamp.today().normalize()
    if period == "Yesterday":
        d0 = d1 = today - ONE_DAY
        load_states = ("post",)  # finished matches
    elif period == "Today":
        d0 = d1 = today
        load_states = ("pre", "post")
    elif period == "Tomorrow":
        d0 = d1 = today + ONE_DAY
        load_states = ("pre",)
    else:  # Next 3 days
        d0 = today
        d1 = today + 3 * ONE_DAY
        load_states = ("pre",)

    with st.spinner("Loading matches..."):
        espn_slugs = tuple(sorted(s for s in ratings if not s.startswith("tsdb.")))
        # Upcoming / scheduled
        pre = []
        if "pre" in load_states:
            pre = list(load_pre(espn_slugs, d0.strftime("%Y-%m-%d"), d1.strftime("%Y-%m-%d")))
            tsdb_slugs = {s for s in ratings if s.startswith("tsdb.")}
            if tsdb_slugs:
                pre = pre + tsdb_pre(tsdb_slugs, d0, d1)
        # Finished (from saved history + live ESPN post for the window)
        post_rows = []
        if "post" in load_states:
            d0s, d1s = d0.strftime("%Y-%m-%d"), d1.strftime("%Y-%m-%d")
            for slug, L in leagues.items():
                if slug not in ratings:
                    continue
                for m in L["m"]:
                    if d0s <= m[0] <= d1s:
                        post_rows.append((slug, L["name"], m[0], m[1], m[2], m[3], m[4]))
            # also try live ESPN post for the window (catches games not yet in DB)
            def _post_one(slug):
                name, rows = fetch_window(slug, d0, d1, ("post",))
                return slug, name, rows
            with ThreadPoolExecutor(12) as ex:
                for slug, name, rows in ex.map(_post_one, espn_slugs):
                    for r in rows:
                        post_rows.append((slug, name or slug, r[0], r[1], r[2],
                                          r[3] if r[3] is not None else None,
                                          r[4] if r[4] is not None else None))

    out = []
    seen_keys = set()
    # finished first so scores are available
    for item in post_rows:
        slug, lname, date, h, a = item[0], item[1], item[2], item[3], item[4]
        hg = item[5] if len(item) > 5 else None
        ag = item[6] if len(item) > 6 else None
        key = (date, norm(h), norm(a))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        r = rate(ratings[slug], h, a)
        if not r:
            continue
        score = f"{int(hg)}-{int(ag)}" if hg is not None and ag is not None else ""
        gg_hit = gg2_hit = "–"
        if score:
            try:
                g1, g2 = (int(x) for x in score.split("-"))
                gg_hit = "✅" if g1 >= 1 and g2 >= 1 else "❌"
                gg2_hit = "✅" if g1 >= 2 and g2 >= 2 else "❌"
            except Exception:
                pass
        out.append({"Match": f"{h} v {a}", "League": lname, "Date": date,
                    "GG %": round(r["gg"], 1), "GG2+ %": round(r["gg2"], 1),
                    "Team GG %": round(r["bt"], 1),
                    "Exp. goals": f"{r['lh']:.1f} - {r['la']:.1f}",
                    "Games": r["games"], "home": h, "away": a,
                    "Score": score, "GG": gg_hit, "GG2+": gg2_hit})
    for slug, lname, date, h, a in pre:
        key = (date, norm(h), norm(a))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        r = rate(ratings[slug], h, a)
        if not r:
            continue
        out.append({"Match": f"{h} v {a}", "League": lname, "Date": date,
                    "GG %": round(r["gg"], 1), "GG2+ %": round(r["gg2"], 1),
                    "Team GG %": round(r["bt"], 1),
                    "Exp. goals": f"{r['lh']:.1f} - {r['la']:.1f}",
                    "Games": r["games"], "home": h, "away": a,
                    "Score": "", "GG": "–", "GG2+": "–"})

    st.caption(f"{len(out)} rated matches in this period "
               f"({sum(1 for x in out if x['Score'])} with a final score).")
    if not out:
        st.info("No rated matches for this period. Try another day or build more history.")
    else:
        df = pd.DataFrame(out).drop_duplicates(subset=["Date", "home", "away"])
        view = df
        strong = view["GG %"] >= min_gg
        if agree:
            strong = strong & (view["Team GG %"] >= 55)
        shown = view[strong].sort_values("GG %", ascending=False).head(25).copy()

        # ---------- odds check ----------
        store = odds_store()
        shown["Market GG %"] = np.nan
        shown["Best Yes odds"] = np.nan
        shown["Bookmakers"] = 0
        shown["_ev"] = None
        evs, ev_status = (None, 0)
        if ODDS_KEY and not shown.empty:
            evs, ev_status = odds_event_list(ODDS_KEY)
        if not ODDS_KEY:
            st.info("Odds check is off. Add ODDS_API_KEY in Secrets (free key from "
                    "the-odds-api.com) to compare these picks with bookmaker odds.")
        elif evs is None:
            st.warning(f"Could not load the odds list (status {ev_status}). "
                       "Check ODDS_API_KEY in Secrets.")
        elif not shown.empty:
            for i, r in shown.iterrows():
                ev = find_event(evs, r["home"], r["away"], r["Date"])
                shown.at[i, "_ev"] = ev
            n_listed = int(shown["_ev"].notna().sum())
            st.caption(f"{n_listed} of these {len(shown)} matches are listed by bookmakers. "
                       "Smaller leagues are often missing.")
            n_fetch = st.slider("How many top picks to fetch odds for", 1, 15, 8)
            if st.button(f"Get odds for the top {n_fetch} (1 credit each)",
                         use_container_width=True):
                for _, r in shown.head(n_fetch).iterrows():
                    ev = r["_ev"]
                    if not isinstance(ev, dict):
                        continue
                    key = (ev["sport"], ev["id"])
                    if key in store and time.time() - store[key][0] < 21600:
                        continue
                    res, left, code = fetch_btts(ev["sport"], ev["id"])
                    if left is not None:
                        st.session_state["odds_left"] = left
                    if res is not None:
                        store[key] = (time.time(), res)
                    if code in (401, 429):
                        st.warning("The odds service refused the request "
                                   f"(status {code}). Check the key or your credits.")
                        break
            for i, r in shown.iterrows():
                ev = r["_ev"]
                if isinstance(ev, dict):
                    got = store.get((ev["sport"], ev["id"]))
                    if got and got[1].get("mkt") is not None:
                        shown.at[i, "Market GG %"] = round(got[1]["mkt"], 1)
                        shown.at[i, "Best Yes odds"] = round(got[1]["best"], 2)
                        shown.at[i, "Bookmakers"] = got[1]["books"]
            if st.session_state.get("odds_left") is not None:
                st.caption(f"Odds credits left this month: {st.session_state['odds_left']}")

        shown["Edge"] = (shown["GG %"] - shown["Market GG %"]).round(1)
        shown["Blend %"] = (0.5 * shown["GG %"] + 0.5 * shown["Market GG %"]).round(1)
        have_odds = shown["Market GG %"].notna().any()
        table = shown
        if have_odds:
            min_mkt = st.slider("Market must also rate GG at least (%)", 40, 70, 55)
            only_mkt = st.checkbox("Show only picks the market agrees with", value=False)
            if only_mkt:
                table = shown[shown["Market GG %"] >= min_mkt]
            table = table.sort_values("Blend %", ascending=False, na_position="last")

        if table.empty:
            st.info("No strong GG matches for this selection. Untick 'Both signals must "
                    "agree' or lower the minimum to see more. Skipping is reasonable.")
        else:
            cols = ["Match", "League", "Date", "GG %", "GG2+ %", "Team GG %",
                    "Exp. goals", "Games"]
            # show final score + hit markers when looking at finished games
            if table["Score"].astype(str).str.len().gt(0).any():
                cols += ["Score", "GG", "GG2+"]
            if have_odds:
                cols += ["Market GG %", "Edge", "Blend %", "Best Yes odds", "Bookmakers"]
            st.dataframe(table[cols], hide_index=True, use_container_width=True)
            if have_odds:
                st.caption("Market GG % is the bookmakers' chance with their margin "
                           "removed. Edge = model minus market. The market is usually "
                           "closer to the truth, so a big positive edge is as likely a "
                           "model mistake as a bargain. Blend % averages the two.")
        with st.expander("Best GG2+ (rarer, usually 12-25%)"):
            s2 = view.sort_values("GG2+ %", ascending=False).head(10)
            gg2_cols = ["Match", "League", "Date", "GG2+ %", "GG %", "Games"]
            if "Score" in s2.columns and s2["Score"].astype(str).str.len().gt(0).any():
                gg2_cols += ["Score", "GG2+"]
            st.dataframe(s2[gg2_cols], hide_index=True, use_container_width=True)

        # keep market numbers on saved picks
        if have_odds:
            saved, ok_read = load_picks()
            if ok_read:
                idx = {p["key"]: p for p in saved}
                upd = False
                for _, r in shown[shown["Market GG %"].notna()].iterrows():
                    p = idx.get(f"{r['Date']}|{r['home']}|{r['away']}")
                    if p is not None and p.get("mkt") != float(r["Market GG %"]):
                        p["mkt"] = float(r["Market GG %"])
                        p["odds"] = float(r["Best Yes odds"])
                        upd = True
                if upd:
                    save_picks(saved)

        # save today's strong picks once, so they can be checked later
        if period == "Today" and not shown.empty:
            saved, ok_read = load_picks()
            if ok_read:
                have = {p["key"] for p in saved}
                new = []
                for _, r in df[(df["GG %"] >= min_gg)
                               & (df["Team GG %"] >= (55 if agree else 0))].iterrows():
                    key = f"{r['Date']}|{r['home']}|{r['away']}"
                    if key not in have:
                        new.append({"key": key, "date": r["Date"], "home": r["home"],
                                    "away": r["away"], "league": r["League"],
                                    "gg": float(r["GG %"]), "gg2": float(r["GG2+ %"]),
                                    "bt": float(r["Team GG %"])})
                if new:
                    save_picks(saved + new)

# ---------------- Saved picks and results ----------------
st.markdown("---")
st.subheader("Saved picks and results")
saved, ok_read = load_picks()
if not ok_read:
    st.warning("Could not read the saved picks from GitHub just now.")
elif not saved:
    st.info("No picks saved yet. Open this page on match day with 'Today' selected.")
else:
    by_date = {}
    for L in leagues.values():
        for d, h, a, hg, ag in L["m"]:
            by_date.setdefault(d, []).append((h, a, hg, ag))
    recs = []
    for p in saved:
        score = ""
        d = pd.Timestamp(p["date"])
        for off in (0, -1, 1):
            for h, a, hg, ag in by_date.get((d + off * ONE_DAY).strftime("%Y-%m-%d"), []):
                if same(p["home"], h) and same(p["away"], a):
                    score = f"{hg}-{ag}"
                    break
            if score:
                break
        gg_i = gg2_i = "–"
        if score:
            hg, ag = (int(x) for x in score.split("-"))
            gg_i = "✅" if hg >= 1 and ag >= 1 else "❌"
            gg2_i = "✅" if hg >= 2 and ag >= 2 else "❌"
        recs.append({"Date": p["date"], "Match": f"{p['home']} v {p['away']}",
                     "League": p["league"], "GG %": round(p["gg"], 1),
                     "GG2+ %": round(p["gg2"], 1),
                     "Market %": round(p["mkt"], 1) if p.get("mkt") is not None else None,
                     "Score": score, "GG": gg_i, "GG2+": gg2_i})
    rdf = pd.DataFrame(recs).sort_values("Date", ascending=False)
    done = rdf[rdf["GG"] != "–"]
    k1, k2 = st.columns(2)
    k1.metric("GG hit rate", f"{int((done['GG'] == '✅').sum())}/{len(done)}"
              if len(done) else "–")
    k2.metric("GG2+ hit rate", f"{int((done['GG2+'] == '✅').sum())}/{len(done)}"
              if len(done) else "–")
    mk_done = done[done["Market %"].notna() & (done["Market %"] >= 55)]
    if len(mk_done):
        st.metric("GG hit rate when the market also said 55%+",
                  f"{int((mk_done['GG'] == '✅').sum())}/{len(mk_done)}")
    st.dataframe(rdf[["Date", "Match", "League", "GG %", "GG2+ %", "Market %",
                      "Score", "GG", "GG2+"]],
                 hide_index=True, use_container_width=True)
    st.caption("Scores fill in after you tap 'Update (last 7 days)' once the matches "
               "have finished. '–' means not played yet or not found.")
