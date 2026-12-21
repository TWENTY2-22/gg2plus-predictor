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
MIN_LEAGUE_MATCHES = 40
MIN_TEAM_GAMES = 5
GOAL_LEAGUES = 50
BUCKET = int(time.time() // 21600)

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
AFRICA_WORDS = ("caf ", "african", "south africa", "nigeria", "ghana", "kenya",
                "uganda", "zambia", "zimbabwe", "egypt", "morocc", "algeria",
                "tunisia", "cameroon", "senegal", "ivory", "ethiopia", "tanzania")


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
    sha = None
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


# ---------------- Name helpers ----------------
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


# ---------------- ESPN: leagues and scoreboards ----------------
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
    """Matches of one league between two dates. Returns (league name, rows)."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
    rng = f"{d0.strftime('%Y%m%d')}-{d1.strftime('%Y%m%d')}"
    try:
        data = requests.get(url, params={"dates": rng, "limit": 500},
                            timeout=12, headers=HEADERS).json()
    except Exception:
        return None, []
    name = None
    try:
        name = str(data["leagues"][0]["name"])
    except Exception:
        pass
    rows = []
    for e in data.get("events") or []:
        try:
            state = e["status"]["type"]["state"]
            if state not in states:
                continue
            comp = e["competitions"][0]["competitors"]
            home = next(c for c in comp if c["homeAway"] == "home")
            away = next(c for c in comp if c["homeAway"] == "away")
            date = pd.to_datetime(e["date"], utc=True).tz_convert(None).strftime("%Y-%m-%d")
            rows.append((date, home["team"]["displayName"], away["team"]["displayName"],
                         _score(home.get("score")), _score(away.get("score"))))
        except Exception:
            continue
    return name, rows


def update_db(db, days, bar=None):
    today = pd.Timestamp.today().normalize()
    chunks, d = [], today - days * ONE_DAY
    while d <= today:
        e = min(d + 29 * ONE_DAY, today)
        chunks.append((d, e))
        d = e + ONE_DAY
    slugs = all_slugs(BUCKET)
    jobs = [(s, c0, c1) for s in slugs for (c0, c1) in chunks]
    leagues = db.setdefault("leagues", {})

    def run(job):
        s, c0, c1 = job
        return s, fetch_window(s, c0, c1, ("post",))

    done = 0
    with ThreadPoolExecutor(16) as ex:
        for s, (name, rows) in ex.map(run, jobs):
            done += 1
            if bar is not None and done % 25 == 0:
                bar.progress(min(done / len(jobs), 1.0),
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
    with ThreadPoolExecutor(16) as ex:
        for slug, name, rows in ex.map(run, slugs):
            for r in rows:
                out.append((slug, name or slug, r[0], r[1], r[2]))
    return out


# ---------------- Page ----------------
st.title("🌍 Leagues")
st.caption("Saved match history for every league ESPN lists, Africa included. "
           "Ratings come from up to 150 days of saved results.")

db = load_db()
c1, c2 = st.columns(2)
b_build = c1.button("Build league history (first time: 3-5 min)", use_container_width=True)
b_upd = c2.button("Update (last 7 days)", use_container_width=True)
msg_box = st.empty()

if b_build or b_upd:
    bar = st.progress(0.0, text="Starting...")
    db = update_db(db, BUILD_DAYS if b_build else 7, bar)
    bar.empty()
    ok, msg = save_db(db)
    msg_box.success("League history updated. " + msg) if ok else \
        msg_box.warning("League history updated here. " + msg)

leagues = db.get("leagues", {})
ratings = build_ratings(db)

if leagues and db.get("updated") and not (b_build or b_upd) \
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
            save_db(db)
        leagues = db.get("leagues", {})
        ratings = build_ratings(db)

n_use = len(ratings)
africa_use = sorted(s for s in ratings if is_africa(s, ratings[s]["name"]))
africa_any = sorted(s for s in leagues if is_africa(s, leagues[s]["name"]))
total_matches = sum(len(L["m"]) for L in leagues.values())

m1, m2, m3 = st.columns(3)
m1.metric("Leagues saved", n_use, f"goal {GOAL_LEAGUES}", delta_color="off")
m2.metric("African leagues", len(africa_use))
m3.metric("Matches saved", f"{total_matches:,}")
if not leagues:
    st.info("Nothing saved yet. Tap **Build league history** and keep this page open "
            "until it finishes.")
else:
    if n_use >= GOAL_LEAGUES:
        st.success(f"✅ {n_use} leagues have enough saved history to be rated "
                   f"({MIN_LEAGUE_MATCHES}+ matches each).")
    else:
        st.warning(f"{n_use} of {GOAL_LEAGUES} leagues are rated so far. Leagues in "
                   "their off-season, or ones ESPN covers lightly, have too few "
                   "recent matches. The count grows as you update.")
    st.caption(f"Last updated {db.get('updated', '?')} UTC. "
               + ("Saved to GitHub." if GH_ON else "No GitHub backup, so it is lost on restart."))
    with st.expander("All saved leagues"):
        rows = []
        for s, L in sorted(leagues.items(), key=lambda kv: -len(kv[1]["m"])):
            rows.append({"League": L["name"], "Code": s,
                         "Region": "Africa" if is_africa(s, L["name"]) else "Other",
                         "Matches": len(L["m"]),
                         "Rated": "✅" if s in ratings else "needs more"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if africa_any:
        st.caption("African competitions found: " + ", ".join(
            leagues[s]["name"] for s in africa_any[:15]))
    else:
        st.caption("No African competitions have saved matches yet.")

# ---------------- Picks ----------------
st.markdown("---")
st.subheader("Picks from the saved leagues")
if not ratings:
    st.info("Picks appear once at least one league is rated.")
else:
    period = st.selectbox("Period", ["Today", "Tomorrow", "Next 3 days"])
    f1, f2 = st.columns(2)
    africa_only = f1.checkbox("Africa only", value=False)
    agree = f2.checkbox("Both signals must agree", value=True)
    min_gg = st.slider("GG is strong from (%)", 40, 75, 55)
    today = pd.Timestamp.today().normalize()
    d0 = today
    d1 = {"Today": today, "Tomorrow": today + ONE_DAY,
          "Next 3 days": today + 3 * ONE_DAY}[period]
    if period == "Tomorrow":
        d0 = d1
    with st.spinner("Loading upcoming matches..."):
        pre = load_pre(tuple(sorted(ratings)), d0.strftime("%Y-%m-%d"),
                       d1.strftime("%Y-%m-%d"))
    out = []
    for slug, lname, date, h, a in pre:
        r = rate(ratings[slug], h, a)
        if not r:
            continue
        out.append({"Match": f"{h} v {a}", "League": lname, "Date": date,
                    "Region": "Africa" if is_africa(slug, lname) else "Other",
                    "GG %": round(r["gg"], 1), "GG2+ %": round(r["gg2"], 1),
                    "Team GG %": round(r["bt"], 1),
                    "Exp. goals": f"{r['lh']:.1f} - {r['la']:.1f}",
                    "Games": r["games"], "home": h, "away": a})
    st.caption(f"{len(pre)} upcoming matches in rated leagues, {len(out)} with enough "
               "history for both teams.")
    if not out:
        st.info("No rated matches for this period. Try 'Next 3 days'.")
    else:
        df = pd.DataFrame(out)
        view = df[df["Region"] == "Africa"] if africa_only else df
        strong = view["GG %"] >= min_gg
        if agree:
            strong = strong & (view["Team GG %"] >= 55)
        shown = view[strong].sort_values("GG %", ascending=False).head(20)
        if shown.empty:
            st.info("No strong GG matches for this selection. Untick 'Both signals "
                    "must agree' or lower the minimum to see more. Skipping is reasonable.")
        else:
            st.dataframe(shown[["Match", "League", "Date", "GG %", "GG2+ %",
                                "Team GG %", "Exp. goals", "Games"]],
                         hide_index=True, use_container_width=True)
        with st.expander("Best GG2+ (rarer, usually 12-25%)"):
            s2 = view.sort_values("GG2+ %", ascending=False).head(10)
            st.dataframe(s2[["Match", "League", "Date", "GG2+ %", "GG %", "Games"]],
                         hide_index=True, use_container_width=True)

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
                                    "bt": float(r["Team GG %"]),
                                    "africa": r["Region"] == "Africa"})
                if new:
                    saved = saved + new
                    _local_write(PK_PATH, saved)
                    gh_write("league_picks.json", saved)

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
                     "GG2+ %": round(p["gg2"], 1), "Score": score,
                     "GG": gg_i, "GG2+": gg2_i, "Africa": p.get("africa", False)})
    rdf = pd.DataFrame(recs).sort_values("Date", ascending=False)
    done = rdf[rdf["GG"] != "–"]
    k1, k2 = st.columns(2)
    k1.metric("GG hit rate", f"{int((done['GG'] == '✅').sum())}/{len(done)}"
              if len(done) else "–")
    k2.metric("GG2+ hit rate", f"{int((done['GG2+'] == '✅').sum())}/{len(done)}"
              if len(done) else "–")
    st.dataframe(rdf[["Date", "Match", "League", "GG %", "GG2+ %", "Score", "GG", "GG2+"]],
                 hide_index=True, use_container_width=True)
    st.caption("Scores fill in after you tap 'Update (last 7 days)' once the matches "
               "have finished. '–' means not played yet or not found.")
