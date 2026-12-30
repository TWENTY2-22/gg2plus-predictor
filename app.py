index, div_index = {}, {}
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
    q = re.sub(                       "'Team GG %' is how often both teams scored in their recent games.")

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
