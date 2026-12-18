"""Offerpath dashboard — `uv run streamlit run app.py`.

UI copy is Indonesian (the daily user); code and comments are English.
"""
from __future__ import annotations

import html
import json
import os
import re
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from offerpath import config, cover_letter, cv_profile, db, evaluate, ltr, matching, notify, pipeline
from offerpath.config import load_preferences
from offerpath.models import ACTIVE_STATUSES, CLOSED_STATUSES, RESPONDED_STATUSES, STATUS_LABEL, STATUSES
from offerpath.scoring import FLAG_LABEL, grade

st.set_page_config(page_title="Offerpath", page_icon=":material/explore:", layout="wide")

# ------------------------------------------------------------------ design
CSS = """
:root{--ink:#0F1B33;--muted:#5B6B85;--line:#DCE4F0;--soft:#EEF2F8;--blue:#1F4FD8;--blue-600:#2563EB;
--blue-50:#EEF3FF;--blue-100:#DCE6FF;--ok:#13723F;--ok-bg:#E6F4EC;--warn:#8A5A00;--warn-bg:#FFF3D6;
--bad:#B42318;--bad-bg:#FDECEA}
.block-container{padding-top:3.4rem;max-width:1320px}
h1,h2,h3,h4{letter-spacing:-.02em}
.op-head{margin-bottom:1.1rem}
.op-head h1{font-size:1.7rem;font-weight:800;margin:0;padding:0;color:var(--ink)}
.op-head p{color:var(--muted);margin:.2rem 0 0;font-size:.92rem}
.eyebrow{font-size:.7rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;color:var(--muted)}
.stat{background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px 16px;height:100%}
.stat .v{font-size:1.65rem;font-weight:800;font-variant-numeric:tabular-nums;color:var(--ink);line-height:1.15;margin-top:6px}
.stat .n{font-size:.78rem;color:var(--muted);margin-top:2px}
.chip{display:inline-flex;align-items:center;font-size:.72rem;font-weight:600;padding:2px 9px;border-radius:999px;
background:var(--soft);color:#3A4A66;white-space:nowrap;line-height:1.6}
.chip.blue{background:var(--blue-50);color:var(--blue)}
.chip.ok{background:var(--ok-bg);color:var(--ok)}
.chip.warn{background:var(--warn-bg);color:var(--warn)}
.chip.bad{background:var(--bad-bg);color:var(--bad)}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.job{display:flex;gap:14px;align-items:flex-start}
.score{min-width:46px;display:flex;flex-direction:column;align-items:center;gap:4px}
.score .num{font-size:1.3rem;font-weight:800;font-variant-numeric:tabular-nums;color:var(--ink);line-height:1}
.grade{display:inline-grid;place-items:center;width:22px;height:22px;border-radius:6px;font-size:.72rem;font-weight:800}
.g-A{background:var(--blue);color:#fff}.g-B{background:var(--blue-100);color:var(--blue)}
.g-C{background:var(--soft);color:#3A4A66}.g-D{background:#F5F7FA;color:#8592A8}
.job-title{font-weight:700;color:var(--ink);font-size:.97rem;line-height:1.3}
.job-meta{color:var(--muted);font-size:.82rem;margin:3px 0 8px}
.detail-title{font-size:1.3rem;font-weight:800;color:var(--ink);line-height:1.25;margin:0}
.big{display:flex;align-items:center;gap:14px;margin:14px 0 4px}
.big .num{font-size:2.6rem;font-weight:800;font-variant-numeric:tabular-nums;color:var(--ink);line-height:1}
.big .grade{width:34px;height:34px;font-size:1rem;border-radius:9px}
.big .adv{font-weight:600;color:var(--ink);font-size:.92rem}
.bars{margin-top:10px}
.bars .row{display:grid;grid-template-columns:118px 1fr 44px;column-gap:12px;align-items:center;margin-top:11px}
.bars .lbl{font-size:.8rem;font-weight:600;color:var(--ink)}
.bars .track{height:7px;background:var(--soft);border-radius:999px;overflow:hidden}
.bars .fill{height:100%;background:var(--blue-600);border-radius:999px}
.bars .val{font-size:.78rem;font-variant-numeric:tabular-nums;text-align:right;color:var(--muted)}
.bars .why{grid-column:2/4;font-size:.75rem;color:var(--muted);margin-top:3px}
.note{font-size:.8rem;color:var(--muted)}
.flag{font-size:.8rem;color:var(--warn);background:var(--warn-bg);padding:6px 10px;border-radius:8px;margin-top:8px}
.col-head{display:flex;justify-content:space-between;align-items:center;font-weight:700;font-size:.8rem;color:var(--ink);
border-bottom:2px solid var(--blue);padding-bottom:6px;margin-bottom:8px}
.col-head span{color:var(--muted);font-variant-numeric:tabular-nums}
.kcard{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:8px}
.kcard b{display:block;font-size:.86rem;color:var(--ink)}
.kcard .t{font-size:.8rem;color:var(--muted);margin-top:2px}
.kcard .d{font-size:.74rem;margin-top:8px;color:var(--muted)}
.kcard .d.late{color:var(--bad);font-weight:600}
.remind{display:flex;gap:10px;align-items:flex-start;background:#fff;border:1px solid var(--line);
border-left:3px solid var(--warn);border-radius:10px;padding:10px 12px;margin-bottom:8px}
.remind b{font-size:.86rem;color:var(--ink)} .remind div{font-size:.8rem;color:var(--muted)}
.tl{list-style:none;padding:0;margin:6px 0 0;border-left:2px solid var(--line)}
.tl li{position:relative;padding:0 0 12px 16px;font-size:.84rem;color:var(--ink)}
.tl li::before{content:"";position:absolute;left:-6px;top:4px;width:10px;height:10px;border-radius:50%;
background:#fff;border:2px solid var(--blue)}
.tl li small{display:block;color:var(--muted);font-size:.74rem}
.empty{border:1px dashed var(--line);border-radius:12px;padding:28px;text-align:center;color:var(--muted);background:#fff}
/* sidebar */
.brand{display:flex;gap:11px;align-items:center;margin:.2rem 0 1.2rem}
.tile{width:38px;height:38px;border-radius:10px;background:var(--blue);color:#fff;font-weight:800;font-size:.95rem;
display:grid;place-items:center;letter-spacing:-.02em}
.brand b{display:block;color:#fff;font-size:1.08rem;letter-spacing:-.01em}
.brand span{display:block;color:#8FA3C8;font-size:.74rem;line-height:1.3;margin-top:2px}
.side-label{font-size:.68rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:#7F93BA;margin:1rem 0 .3rem}
.side-card{background:#14244A;border:1px solid #22355F;border-radius:10px;padding:10px 12px;font-size:.78rem;color:#C5D3EE}
.side-card b{color:#fff;font-variant-numeric:tabular-nums}
.side-card .r{display:flex;justify-content:space-between;gap:12px;padding:4px 0}
.side-card .r+.r{border-top:1px solid #22355F}
[class*="st-key-open_"] button{padding:0 2px;min-height:0;font-size:.8rem}
"""
st.html(f"<style>{CSS}</style>")

SOURCE_LABEL = {"linkedin": "LinkedIn", "indeed": "Indeed", "google": "Google Jobs", "glassdoor": "Glassdoor",
                "kalibrr": "Kalibrr", "glints": "Glints", "dealls": "Dealls", "greenhouse": "Career page",
                "lever": "Career page", "ashby": "Career page", "smartrecruiters": "Career page", "instagram": "Instagram", "x": "X",
                "linkedin_post": "LinkedIn post", "telegram": "Telegram", "whatsapp": "WhatsApp",
                "website": "Website", "lainnya": "Lainnya", "manual": "Manual"}
TIER = {"tier1": ("Perusahaan besar", "blue"), "tier2": ("Startup potensial", "ok"), "unknown": ("Belum dikenal", "")}
PAID = {"paid": ("Dibayar", "ok"), "unpaid": ("Unpaid", "bad"), "unknown": ("Gaji tidak disebut", "")}
PART_LABEL = {"role_fit": "Kecocokan role", "internship": "Magang", "location": "Lokasi", "paid": "Kompensasi",
              "company": "Perusahaan", "skill_match": "Skill match", "goal_bonus": "Bonus karier"}
FETCH_SOURCES = {"jobspy": "LinkedIn · Indeed · Google", "kalibrr": "Kalibrr", "glints": "Glints",
                 "dealls": "Dealls", "careers": "Career page perusahaan"}


def e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{e(text)}</span>'


def sources_text(s: str | None) -> list[str]:
    return list(dict.fromkeys(SOURCE_LABEL.get(x, x) for x in (s or "").split(",") if x))


def header(title: str, sub: str) -> None:
    st.html(f'<div class="op-head"><h1>{e(title)}</h1><p>{e(sub)}</p></div>')


def stats(items: list[tuple[str, str, str]]) -> None:
    for col, (label, value, note) in zip(st.columns(len(items)), items):
        col.html(f'<div class="stat"><div class="eyebrow">{e(label)}</div><div class="v">{e(value)}</div>'
                 f'<div class="n">{e(note)}</div></div>')


def bars_html(breakdown: dict) -> str:
    prefs = load_preferences()
    w = prefs["weights"]
    labels = {**PART_LABEL, "goal_bonus": prefs["goal"]["label"]}
    rows = []
    for k, p in breakdown["parts"].items():
        if not w.get(k):  # component switched off by the profile (e.g. internship for full-time)
            continue
        pct = max(0, min(100, p["score"] / w[k] * 100))
        rows.append(f'<div class="row"><div class="lbl">{e(labels.get(k, k))}</div><div class="track">'
                    f'<div class="fill" style="width:{pct:.0f}%"></div></div>'
                    f'<div class="val">{p["score"]:.1f}/{w[k]}</div><div class="why">{e(p["reason"])}</div></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


def big_score(breakdown: dict) -> str:
    letter, advice = grade(breakdown["total"])
    flags = [FLAG_LABEL.get(f, f) for f in breakdown.get("flags", []) if f != "not_internship"]
    flag = f'<div class="flag">Perhatikan: {e(", ".join(flags))}</div>' if flags else ""
    return (f'<div class="big"><span class="num">{breakdown["total"]:.0f}</span>'
            f'<span class="grade g-{letter}">{letter}</span><span class="adv">{e(advice)}</span></div>{flag}')


def plot_style(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="#fff", plot_bgcolor="#fff",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color="#5B6B85"), showlegend=False,
        hoverlabel=dict(bgcolor="#0F1B33", font_color="#fff", bordercolor="#0F1B33"), bargap=0.45,
    )
    return fig


def bar(x, y, horizontal=False, hover="%{y}: %{x}") -> go.Figure:
    """Single-series bar chart: one blue, direct value labels, no value axis or legend."""
    top = max(max(y, default=0), 1) * 1.18  # headroom so the outside labels never clip
    fig = go.Figure(go.Bar(
        x=y if horizontal else x, y=x if horizontal else y, orientation="h" if horizontal else "v",
        marker=dict(color="#2563EB", cornerradius=4), hovertemplate=hover + "<extra></extra>",
        text=y, textposition="outside", cliponaxis=False, textfont=dict(color="#0F1B33", size=12)))
    value_axis = dict(range=[0, top], visible=False)
    cat_axis = dict(showgrid=False, ticks="", linecolor="#DCE4F0")
    fig.update_layout(xaxis=value_axis if horizontal else cat_axis, yaxis=cat_axis if horizontal else value_axis)
    return fig


# -------------------------------------------------------------------- data
@st.cache_resource
def get_conn():
    return db.connect()


conn = get_conn()
if pipeline.needs_rescore(conn):  # scores were computed under another profile
    pipeline.rescore_all(conn)


def jobs_df() -> pd.DataFrame:
    rows = db.list_jobs(conn)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(r) for r in rows])
    b = df["breakdown"].map(lambda s: json.loads(s) if s else {})
    df["tier"] = b.map(lambda x: x.get("tier", "unknown"))
    df["paid"] = b.map(lambda x: x.get("paid", "unknown"))
    df["intern"] = b.map(lambda x: "not_internship" not in x.get("flags", []))
    df["grade"] = df["score"].map(lambda s: grade(s)[0])
    df["src"] = df["sources"].map(sources_text)
    return df


# ----------------------------------------------------------------- sidebar
PAGES = {"radar": "Radar lowongan", "sosmed": "Tambah dari sosmed", "tracker": "Tracker lamaran",
         "analitik": "Analitik", "eval": "Labeling & evaluasi", "profil": "Profil & CV"}
reminders = pipeline.reminders(conn)
apps_all = db.list_applications(conn)

with st.sidebar:
    st.html('<div class="brand"><div class="tile">OP</div><div><b>Offerpath</b>'
            '<span>Internship tracker</span></div></div>')
    profiles = {p["id"]: p for p in config.list_profiles()}
    active_pid = config.active_profile()
    st.html('<div class="side-label">Profil aktif</div>')
    picked = st.selectbox("Profil", list(profiles), index=list(profiles).index(active_pid),
                          format_func=lambda k: profiles[k]["label"] + (" ·  CV" if profiles[k]["custom"] else ""),
                          label_visibility="collapsed")
    if picked != active_pid:
        config.set_active_profile(picked)
        n_rescored = pipeline.rescore_all(conn)
        st.session_state.sel = None
        st.toast(f"Profil diganti ke {profiles[picked]['label']} · {n_rescored} lowongan dinilai ulang")
        st.rerun()
    st.html('<div class="side-label">Menu</div>')
    page = st.radio("Menu", list(PAGES), format_func=lambda k: PAGES[k] + (
        f"  ·  {len(reminders)}" if k == "tracker" and reminders else ""), label_visibility="collapsed")

    st.html('<div class="side-label">Ambil lowongan baru</div>')
    with st.expander("Atur & jalankan scraping"):
        prefs = load_preferences()
        avail = [k for k in FETCH_SOURCES if k != "careers" or prefs.get("careers")]
        srcs = st.multiselect("Sumber", avail, default=[k for k in avail if prefs["sources"].get(k)],
                              format_func=FETCH_SOURCES.get)
        terms = st.multiselect("Kata kunci", prefs["search"]["terms"], default=prefs["search"]["terms"][:3])
        locs = st.multiselect("Lokasi (LinkedIn/Indeed/Google)", prefs["search"]["locations"],
                              default=prefs["search"]["locations"][:2])
        n = st.slider("Hasil per query", 5, 50, prefs["search"]["results_per_query"], 5)
        if st.button("Mulai scraping", type="primary", use_container_width=True, disabled=not (srcs and terms)):
            with st.status("Mengambil lowongan…", expanded=True) as box:
                res = pipeline.run_fetch(conn, sources={s: True for s in srcs}, on_progress=box.write,
                                         terms=terms, locations=locs or prefs["search"]["locations"][:1],
                                         results_per_query=n)
                box.update(label=f"Selesai · {res.get('fetched', 0)} diambil, {res.get('new', 0)} baru"
                                 + (f", {len(res['errors'])} sumber gagal" if res["errors"] else ""),
                           state="complete" if not res["errors"] else "error")
    if st.button("Hitung ulang skor", use_container_width=True, help="Setelah mengubah file config/profil"):
        st.toast(f"{pipeline.rescore_all(conn)} lowongan dinilai ulang")

    total_jobs = conn.execute("SELECT COUNT(*) FROM jobs WHERE hidden = 0").fetchone()[0]
    active = sum(a["status"] in ACTIVE_STATUSES for a in apps_all)
    rows = [("Lowongan dipantau", total_jobs), ("Lamaran berjalan", active), ("Perlu follow-up", len(reminders))]
    st.html('<div class="side-label">Ringkasan</div><div class="side-card">'
            + "".join(f'<div class="r"><span>{label}</span><b>{v}</b></div>' for label, v in rows) + "</div>")


# ------------------------------------------------------------------- radar
def page_radar() -> None:
    df = jobs_df()
    if df.empty:
        header("Radar lowongan", "Belum ada data")
        st.html('<div class="empty">Belum ada lowongan. Buka <b>Ambil lowongan baru</b> di sidebar, '
                'atau tambahkan dari postingan sosmed.</div>')
        return
    n_src = len({s for lst in df["src"] for s in lst})
    header("Radar lowongan", f"{len(df)} lowongan dari {n_src} sumber, diurutkan berdasarkan kecocokan dengan "
                             f"preferensimu.")

    c = st.columns([1.1, 1.3, 1.3, 1.3, 1.6])
    min_score = c[0].slider("Skor minimum", 0, 100, 45)
    tiers = c[1].multiselect("Perusahaan", list(TIER), format_func=lambda t: TIER[t][0], placeholder="Semua")
    roles = c[2].multiselect("Role", sorted(df["role_label"].dropna().unique()), placeholder="Semua")
    src_opts = sorted({s for lst in df["src"] for s in lst})
    src_pick = c[3].multiselect("Sumber", src_opts, placeholder="Semua")
    q = c[4].text_input("Cari", placeholder="judul, perusahaan, kota…")
    t = st.columns(3)
    only_intern = t[0].toggle("Hanya magang", True)
    hide_unpaid = t[1].toggle("Tanpa unpaid", True)
    hide_tracked = t[2].toggle("Belum dilacak saja", False)

    f = df[df["score"] >= min_score]
    if tiers:
        f = f[f["tier"].isin(tiers)]
    if roles:
        f = f[f["role_label"].isin(roles)]
    if src_pick:
        f = f[f["src"].map(lambda lst: any(s in lst for s in src_pick))]
    if only_intern:
        f = f[f["intern"]]
    if hide_unpaid:
        f = f[f["paid"] != "unpaid"]
    if hide_tracked:
        f = f[f["app_status"].isna()]
    if q:
        f = f[(f["title"] + " " + f["company"] + " " + f["location"].fillna("")).str.contains(q, case=False,
                                                                                               regex=False)]

    stats([("Cocok dengan filter", f"{len(f)}", f"dari {len(df)} lowongan"),
           ("Grade A", f"{int((f['grade'] == 'A').sum())}", "prioritas minggu ini"),
           ("Perusahaan besar", f"{int((f['tier'] == 'tier1').sum())}",
            f"+ {int((f['tier'] == 'tier2').sum())} startup potensial"),
           ("Jelas dibayar", f"{int((f['paid'] == 'paid').sum())}", "sisanya tidak menyebut gaji")])
    st.write("")

    if f.empty:
        st.html('<div class="empty">Tidak ada lowongan yang cocok. Coba turunkan skor minimum.</div>')
        return

    per_page = 12
    pages = max(1, -(-len(f) // per_page))
    pg = min(st.session_state.get("pg", 0), pages - 1)
    ids = list(f["id"])
    sel = st.session_state.get("sel")
    if sel not in ids:
        sel = ids[pg * per_page]
    st.html(f"<style>.st-key-card_{sel}{{border-color:var(--blue)!important;"
            f"box-shadow:inset 3px 0 0 var(--blue)}}</style>")

    left, right = st.columns([1, 1.05], gap="large")
    with left:
        for _, j in f.iloc[pg * per_page:(pg + 1) * per_page].iterrows():
            letter = j["grade"]
            tier_txt, tier_kind = TIER[j["tier"]]
            status = (chip(STATUS_LABEL[j["app_status"]], "warn") if isinstance(j["app_status"], str) else "")
            with st.container(border=True, key=f"card_{j['id']}"):
                st.html(
                    f'<div class="job"><div class="score"><span class="num">{j["score"]:.0f}</span>'
                    f'<span class="grade g-{letter}">{letter}</span></div><div>'
                    f'<div class="job-title">{e(j["title"])}</div>'
                    f'<div class="job-meta">{e(j["company"])} · {e(j["location"] or "Lokasi tidak disebut")}</div>'
                    f'<div class="chips">{chip(j["role_label"] or "Lainnya", "blue")}'
                    f'{chip(tier_txt, tier_kind) if j["tier"] != "unknown" else ""}'
                    f'{chip(PAID[j["paid"]][0], PAID[j["paid"]][1]) if j["paid"] != "unknown" else ""}'
                    f'{"".join(chip(s) for s in j["src"])}{status}</div></div></div>')
                if j["id"] != sel and st.button("Lihat detail →", key=f"open_{j['id']}", type="tertiary"):
                    st.session_state.sel = j["id"]
                    st.rerun()
        p1, p2, p3 = st.columns([1, 2, 1])
        if p1.button("← Sebelumnya", disabled=pg == 0, use_container_width=True):
            st.session_state.pg, st.session_state.sel = pg - 1, None
            st.rerun()
        p2.html(f'<div class="note" style="text-align:center;padding-top:8px">Halaman {pg + 1} dari {pages}</div>')
        if p3.button("Berikutnya →", disabled=pg >= pages - 1, use_container_width=True):
            st.session_state.pg, st.session_state.sel = pg + 1, None
            st.rerun()

    with right:
        j = f[f["id"] == sel].iloc[0]
        b = json.loads(j["breakdown"])
        with st.container(border=True, key="detail"):
            st.html(f'<div class="eyebrow">{e(j["company"])}</div><p class="detail-title">{e(j["title"])}</p>'
                    f'<div class="job-meta">{e(j["location"] or "Lokasi tidak disebut")} · '
                    f'{e(", ".join(j["src"]))}{" · diposting " + e(j["date_posted"]) if j["date_posted"] else ""}'
                    f'</div>{big_score(b)}{bars_html(b)}')
            st.write("")
            cur = j["app_status"] if isinstance(j["app_status"], str) else None
            if cur:
                st.html(f'<div class="note">Status sekarang: {chip(STATUS_LABEL[cur], "warn")}</div>')
            a1, a2 = st.columns(2)
            if a1.button("Sudah daftar", type="primary", use_container_width=True, icon=":material/send:"):
                pipeline.change_status(conn, sel, "sudah_daftar", "Didaftarkan dari Radar")
                st.rerun()
            if a2.button("Mau daftar", use_container_width=True, icon=":material/edit_note:"):
                pipeline.change_status(conn, sel, "mau_daftar")
                st.rerun()
            a3, a4 = st.columns(2)
            if a3.button("Simpan", use_container_width=True, icon=":material/bookmark:"):
                pipeline.change_status(conn, sel, "disimpan")
                st.rerun()
            if a4.button("Sembunyikan", use_container_width=True, icon=":material/visibility_off:"):
                db.hide_job(conn, sel)
                st.session_state.sel = None
                st.rerun()
            if j["url"]:
                st.link_button("Buka lowongan", j["url"], use_container_width=True, icon=":material/open_in_new:")
            label_control(sel)
            cv_fit_panel(sel)
            letter_panel(sel)
            with st.expander("Deskripsi lengkap"):
                st.markdown(j["description"] or "_Tidak ada deskripsi._")


# ------------------------------------------------------------------ sosmed
def page_sosmed() -> None:
    header("Tambah dari sosmed", "Tempel caption lowongan dari Instagram, X, LinkedIn post, Telegram, grup WA, "
                                 "atau teks poster. Posisi, perusahaan, lokasi, gaji dan deadline diekstrak "
                                 "otomatis, lalu dinilai dengan aturan yang sama.")
    left, right = st.columns([1.1, 1], gap="large")
    with left, st.form("add_post", clear_on_submit=True, border=True):
        text = st.text_area("Teks postingan", height=260, placeholder="OPEN RECRUITMENT — Machine Learning Intern di "
                                                                      "PT …\nLokasi: Jakarta\nUang saku …")
        c1, c2 = st.columns(2)
        source = c1.selectbox("Sumber", ["instagram", "x", "linkedin_post", "telegram", "whatsapp", "website",
                                         "lainnya"], format_func=SOURCE_LABEL.get)
        url = c2.text_input("Link (opsional)")
        ok = st.form_submit_button("Analisis & simpan", type="primary", use_container_width=True)
    with right:
        if ok and text.strip():
            with st.spinner("Mengekstrak…"):
                job_id, score, method = pipeline.add_post(conn, text, source, url)
            row = db.get_job(conn, job_id)
            with st.container(border=True):
                st.html(f'<div class="eyebrow">{e(row["company"])}</div><p class="detail-title">{e(row["title"])}</p>'
                        f'<div class="job-meta">{e(row["location"] or "Lokasi tidak disebut")} · '
                        f'ekstraksi: {e(method)}</div>{big_score(score)}{bars_html(score)}')
            st.session_state.sel = job_id
            if method.startswith("heuristic"):
                st.caption("Isi `GEMINI_API_KEY` di `.env` agar ekstraksi memakai LLM (jauh lebih akurat).")
        else:
            st.html('<div class="empty">Hasil analisis akan muncul di sini.</div>')


# ----------------------------------------------------------------- tracker
def page_tracker() -> None:
    apps = db.list_applications(conn)
    header("Tracker lamaran", f"{len(apps)} lamaran dilacak · {sum(a['status'] in ACTIVE_STATUSES for a in apps)} "
                              f"sedang berjalan")
    if reminders:
        st.html('<div class="eyebrow" style="margin-bottom:8px">Perlu ditindaklanjuti</div>' + "".join(
            f'<div class="remind"><div><b>{e(r["company"])} — {e(r["title"])}</b><div>{e(r["text"])}</div></div></div>'
            for r in reminders))
    if not apps:
        st.html('<div class="empty">Belum ada lamaran. Pilih lowongan di <b>Radar</b> lalu klik '
                '<b>Sudah daftar</b>.</div>')
        return

    adf = pd.DataFrame([dict(a) for a in apps])
    show_closed = st.toggle("Tampilkan yang sudah selesai", False)
    board = [(k, lbl) for k, lbl in STATUSES if show_closed or k not in CLOSED_STATUSES]
    counts = adf["status"].value_counts()
    filled = [(k, lbl) for k, lbl in board if counts.get(k, 0)]
    today = date.today().isoformat()
    for i in range(0, len(filled), 4):
        for col, (key, label) in zip(st.columns(4), filled[i:i + 4]):
            cards = "".join(
                f'<div class="kcard"><b>{e(a["company"])}</b><div class="t">{e(a["title"])}</div>'
                + (f'<div class="d{" late" if a["next_action_date"] <= today else ""}">{e(a["next_action"])} · '
                   f'{e(a["next_action_date"])}</div>' if a["next_action_date"] and key not in CLOSED_STATUSES else "")
                + "</div>" for _, a in adf[adf["status"] == key].iterrows())
            col.html(f'<div class="col-head">{e(label)}<span>{counts[key]}</span></div>{cards}')

    st.divider()
    st.html('<div class="eyebrow">Update lamaran</div>')
    options = {a["job_id"]: f"{a['company']} — {a['title']}" for a in apps}
    job_id = st.selectbox("Lamaran", list(options), format_func=options.get, label_visibility="collapsed")
    a = next(x for x in apps if x["job_id"] == job_id)
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1, st.form(f"upd_{job_id}", border=True):
        keys = list(STATUS_LABEL)
        s1, s2 = st.columns(2)
        new_status = s1.selectbox("Status", keys, index=keys.index(a["status"]), format_func=STATUS_LABEL.get)
        note = s2.text_input("Catatan perubahan", placeholder="mis. dapat undangan interview HR")
        n1, n2 = st.columns(2)
        nxt = n1.text_input("Langkah berikutnya", a["next_action"] or "")
        nxt_date = n2.date_input("Tanggal tindak lanjut",
                                 value=date.fromisoformat(a["next_action_date"]) if a["next_action_date"] else None)
        m1, m2 = st.columns(2)
        cv = m1.text_input("Versi CV", a["cv_version"] or "", placeholder="mis. cv-ml-v3")
        contact = m2.text_input("Kontak recruiter", a["contact"] or "")
        notes = st.text_area("Catatan", a["notes"] or "", placeholder="Pertanyaan interview, gaji yang ditawarkan, …")
        if st.form_submit_button("Simpan perubahan", type="primary"):
            if new_status != a["status"]:
                pipeline.change_status(conn, job_id, new_status, note)
            fields = {"cv_version": cv, "contact": contact, "notes": notes}
            if new_status == a["status"] and nxt_date:
                fields |= {"next_action": nxt, "next_action_date": nxt_date.isoformat()}
            db.update_application(conn, job_id, **fields)
            st.rerun()
    with c2:
        items = "".join(f'<li>{e(STATUS_LABEL[ev["status"]])}<small>{e(ev["created_at"][:10])}'
                        f'{" · " + e(ev["note"]) if ev["note"] else ""}</small></li>'
                        for ev in db.events_for(conn, job_id))
        st.html(f'<div class="eyebrow">Riwayat proses</div><ul class="tl">{items}</ul>')
        if a["url"]:
            st.link_button("Buka lowongan", a["url"], icon=":material/open_in_new:")


# ---------------------------------------------------------------- analitik
def page_analitik() -> None:
    header("Analitik", "Seberapa efektif proses melamarmu, dan dari mana lowongan terbaik datang.")
    df = jobs_df()
    apps = db.list_applications(conn)
    if df.empty:
        st.html('<div class="empty">Belum ada data.</div>')
        return
    events = pd.DataFrame([dict(x) for x in db.all_events(conn)])
    sent = [a for a in apps if a["applied_at"]]
    responded = {a["job_id"] for a in apps if a["status"] in RESPONDED_STATUSES}
    if not events.empty:
        responded |= set(events[events["status"].isin(RESPONDED_STATUSES)]["job_id"])
    rate = len(responded) / len(sent) * 100 if sent else 0
    stats([("Lowongan dipantau", f"{len(df)}", f"{int((df['grade'] == 'A').sum())} grade A"),
           ("Lamaran terkirim", f"{len(sent)}", "target 5–10 per minggu"),
           ("Response rate", f"{rate:.0f}%", "tes, interview, atau keputusan"),
           ("Sedang berjalan", f"{sum(a['status'] in ACTIVE_STATUSES for a in apps)}", "belum ada keputusan")])
    st.write("")

    c1, c2 = st.columns(2, gap="large")
    stages = ["sudah_daftar", "tes_online", "interview_hr", "interview_user", "offer", "diterima"]
    reached = [0] * len(stages)
    if not events.empty:
        order = {s: i for i, s in enumerate(stages)}
        best = events[events["status"].isin(stages)].groupby("job_id")["status"].agg(lambda s: max(order[x] for x in s))
        reached = [int((best >= i).sum()) for i in range(len(stages))]
    with c1, st.container(border=True):
        st.html('<div class="eyebrow">Funnel lamaran</div><div class="note">Berapa lamaran yang pernah '
                'mencapai tiap tahap</div>')
        if sum(reached):
            fig = bar([STATUS_LABEL[s] for s in stages][::-1], reached[::-1], horizontal=True,
                      hover="%{y}: %{x} lamaran")
            st.plotly_chart(plot_style(fig, 280), use_container_width=True, config={"displayModeBar": False})
        else:
            st.html('<div class="empty">Funnel muncul setelah kamu menandai lamaran sebagai <b>Sudah daftar</b>.</div>')
    with c2, st.container(border=True):
        st.html('<div class="eyebrow">Distribusi grade</div><div class="note">A ≥ 75 · B ≥ 60 · C ≥ 45 · D &lt; 45'
                '</div>')
        g = df["grade"].value_counts().reindex(list("ABCD"), fill_value=0)
        fig = bar(list(g.index), [int(v) for v in g.values], hover="Grade %{x}: %{y} lowongan")
        st.plotly_chart(plot_style(fig, 280), use_container_width=True, config={"displayModeBar": False})

    c3, c4 = st.columns(2, gap="large")
    src = df["src"].explode().value_counts().sort_values()
    with c3, st.container(border=True):
        st.html('<div class="eyebrow">Lowongan per sumber</div><div class="note">Satu lowongan bisa muncul di '
                'beberapa sumber</div>')
        fig = bar(list(src.index), [int(v) for v in src.values], horizontal=True, hover="%{y}: %{x} lowongan")
        st.plotly_chart(plot_style(fig, 300), use_container_width=True, config={"displayModeBar": False})
    with c4, st.container(border=True):
        st.html('<div class="eyebrow">Lamaran per minggu</div><div class="note">Minggu dimulai hari Senin</div>')
        if sent:
            wk = (pd.Series(pd.to_datetime([a["applied_at"] for a in sent]).tz_localize(None))
                  .dt.to_period("W-SUN").dt.start_time.dt.strftime("%d %b").value_counts().sort_index())
            fig = bar(list(wk.index), [int(v) for v in wk.values], hover="Minggu %{x}: %{y} lamaran")
            st.plotly_chart(plot_style(fig, 300), use_container_width=True, config={"displayModeBar": False})
        else:
            st.html('<div class="empty">Belum ada lamaran terkirim.</div>')

    with st.expander("Lihat sebagai tabel"):
        t1, t2 = st.columns(2)
        t1.dataframe(pd.DataFrame({"Tahap": [STATUS_LABEL[s] for s in stages], "Lamaran": reached}),
                     hide_index=True, use_container_width=True)
        t2.dataframe(src.sort_values(ascending=False).rename_axis("Sumber").reset_index(name="Lowongan"),
                     hide_index=True, use_container_width=True)


# ------------------------------------------------------------- labeling/eval
LABEL_TARGET = {"dev": 150, "test": 100}
SPLIT_LABEL = {"test": "Test set (resmi)", "dev": "Dev set", "all": "Semua label"}


def _save_label(job_id: str, origin: str, value=None, key: str | None = None) -> None:
    label = st.session_state.get(key) if key else value
    db.set_label(conn, job_id, load_preferences()["profile"]["id"], label, origin)


ISSUE_LABEL = {"unsupported_skill": "Skill tidak ada di CV", "unsupported_number": "Angka tidak ada di CV/lowongan",
               "wrong_company": "Menyebut perusahaan lain", "missing_company": "Nama perusahaan tidak disebut",
               "bad_citation": "Rujukan bukti tidak valid"}


def cv_fit_panel(job_id: str) -> None:
    """Which of my projects is closest to this job, by meaning rather than keywords."""
    cv = cover_letter.load_cv()
    if not cv or not matching.available():
        return
    with st.expander("Proyek CV paling relevan", icon=":material/join_inner:"):
        key = f"fit_{job_id}"
        if key not in st.session_state:
            st.caption("Dicocokkan secara makna (embedding lokal, CV tidak dikirim ke mana pun). Dipakai untuk "
                       "menjelaskan kecocokan, bukan untuk skor: di evaluasi, kemiripan CV tidak memperbaiki ranking.")
            if st.button("Cari proyek yang paling cocok", key=f"btn_{key}", icon=":material/search:"):
                with st.spinner("Memuat model & mencocokkan…"):
                    st.session_state[key] = matching.top_evidence(conn, db.get_job(conn, job_id), cv)
                st.rerun()
            return
        for ev_ in st.session_state[key]:
            st.html(f'<div class="note"><b>{e(ev_["source"])}</b> · kemiripan {ev_["similarity"]:.2f}<br>'
                    f'{e(ev_["text"])}</div>')


def letter_panel(job_id: str) -> None:
    """Draft a cover letter from the stored CV and show the guardrail verdict."""
    with st.expander("Draf cover letter", icon=":material/edit_document:"):
        if not cover_letter.load_cv():
            st.caption("Simpan CV dulu di halaman **Profil & CV** (disimpan lokal, tidak di-commit).")
            return
        c1, c2 = st.columns([1, 1.4])
        lang = c1.segmented_control("Bahasa", ["en", "id"], default="en", key=f"lang_{job_id}",
                                    format_func={"en": "English", "id": "Indonesia"}.get, label_visibility="collapsed")
        if c2.button("Buat draf", key=f"mk_{job_id}", use_container_width=True, icon=":material/auto_awesome:"):
            with st.spinner("Menyusun dari bukti di CV…"):
                st.session_state[f"letter_{job_id}"] = cover_letter.generate(conn, job_id, lang or "en")
        res = st.session_state.get(f"letter_{job_id}")
        if not res:
            st.caption("Setiap kalimat diambil dari proyek di CV yang paling relevan dengan lowongan ini, lalu dicek "
                       "otomatis: tidak boleh ada skill, angka, atau nama perusahaan yang tidak didukung CV.")
            return
        rep = res["report"]
        verdict = (chip("Lolos guardrail", "ok") if rep["passed"] else
                   chip(f'{len(rep["issues"])} masalah', "bad"))
        issues = "".join(f'<div class="note">• {e(ISSUE_LABEL.get(i["type"], i["type"]))}: <b>{e(i["detail"])}</b>'
                         f'</div>' for i in rep["issues"])
        st.html(f'<div class="chips">{verdict}{chip(res["method"])}</div>{issues}')
        for n in res["notes"]:
            st.caption(n)
        st.text_area("Draf", res["letter"], height=320, key=f"txt_{job_id}_{id(res)}", label_visibility="collapsed")
        st.caption("Bukti yang dipakai: " + " · ".join(dict.fromkeys(ev["source"] for ev in res["evidence"])))


def label_control(job_id: str) -> None:
    """Graded relevance control shown in the Radar detail panel."""
    pid = load_preferences()["profile"]["id"]
    cur = db.labels_for(conn, pid).get(job_id)
    key = f"lbl_{pid}_{job_id}"
    st.segmented_control("Relevan buatmu? (dipakai untuk evaluasi)", [2, 1, 0], format_func=db.LABELS.get,
                         default=cur, key=key, on_change=_save_label, args=(job_id, "radar"),
                         kwargs={"key": key}, width="stretch")


def metric_rows(res: dict) -> str:
    rows = []
    for name, m in sorted(res["rankers"].items(), key=lambda x: -x[1]["ndcg"]):
        lo, hi = m.get("ndcg_ci", (None, None))
        band = (f'<div style="position:absolute;left:{lo * 100:.0f}%;width:{(hi - lo) * 100:.0f}%;top:-3px;'
                f'height:13px;border-left:2px solid #9AA8BF;border-right:2px solid #9AA8BF"></div>') if lo is not None else ""
        auc = f'{m["auc"]:.2f}' if m.get("auc") is not None else "—"
        ci = f"95% CI {lo:.2f}–{hi:.2f} · " if lo is not None else "rata-rata 200 urutan acak · "
        if m.get("auc_ci"):
            auc += f' ({m["auc_ci"][0]:.2f}–{m["auc_ci"][1]:.2f})'

        strong = "font-weight:800" if name == "rules" else ""
        rows.append(
            f'<div class="row"><div class="lbl" style="{strong}">{e(evaluate.RANKER_LABEL.get(name, name))}</div>'
            f'<div class="track" style="position:relative;overflow:visible"><div class="fill" '
            f'style="width:{m["ndcg"] * 100:.0f}%"></div>{band}</div><div class="val">{m["ndcg"]:.2f}</div>'
            f'<div class="why">{ci}Precision@{res["k"]} {m["precision"]:.2f} · AUC {auc}</div></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


FEATURE_LABEL = {"log_gate": "Gerbang lokasi/senioritas (pengali)", "flag:abroad": "Penalti: luar negeri",
                 "flag:foreign_remote": "Penalti: remote luar negeri", "flag:outside_area": "Penalti: luar area",
                 "flag:senior": "Penalti: senior", "flag:not_internship": "Penalti: bukan magang",
                 "flag:unpaid": "Penalti: unpaid", "flag:off_target_role": "Penalti: role tidak relevan"}


def ltr_panel(pid: str) -> None:
    """Train the weights from dev labels and show what the labels say about each component."""
    model = ltr.load_model(conn, pid)
    with st.container(border=True):
        st.html('<div class="eyebrow">Learning to rank · bobot yang dipelajari dari label</div><div class="note" '
                'style="margin-top:4px">Dilatih hanya dari label <b>dev</b> (pairwise logistic, bobot tidak boleh '
                'berlawanan arah). Bandingkan dengan aturan manual di <b>test set</b>. Bobot 0 berarti labelmu '
                'tidak memberi bukti untuk komponen itu, bukan berarti komponennya tidak penting.</div>')
        c1, c2 = st.columns([1.5, 3])
        if c1.button("Latih dari label dev", use_container_width=True, icon=":material/model_training:"):
            try:
                with st.spinner("Melatih…"):
                    ltr.train(conn, pid)
                st.rerun()
            except ValueError as err:
                st.error(str(err))
        if not model:
            return
        c2.html(f'<div class="note" style="padding-top:8px">{model["n_train"]} label dev · L2 {model["l2"]} · '
                f'CV NDCG@10 {model["cv_ndcg"].get(str(model["l2"]), max(model["cv_ndcg"].values())):.3f}'
                f' · dilatih {e(model["trained_at"][:16].replace("T", " "))} UTC</div>')
        prefs = load_preferences(pid)
        labels = {**PART_LABEL, "goal_bonus": prefs["goal"]["label"], **FEATURE_LABEL}
        table = ltr.weight_table(model)
        top = max((abs(d["weight"]) for d in table), default=0) or 1
        rows = "".join(
            f'<div class="row"><div class="lbl">{e(labels.get(d["feature"], d["feature"]))}</div><div class="track">'
            f'<div class="fill" style="width:{abs(d["weight"]) / top * 100:.0f}%;'
            f'{"background:var(--bad)" if d["weight"] < 0 else ""}"></div></div>'
            f'<div class="val">{d["weight"]:+.2f}</div></div>' for d in table)
        st.html(f'<div class="bars">{rows}</div>')


def ablation_rows(res: dict) -> str:
    prefs = load_preferences()
    labels = {**PART_LABEL, "goal_bonus": prefs["goal"]["label"]}
    items = sorted(res["ablation"].items(), key=lambda x: x[1])
    top = max((abs(d) for _, d in items), default=0) or 1
    rows = []
    for part, d in items:
        gain = -d  # how much NDCG drops without this component = what it contributes
        verdict = "membantu" if gain > 0.005 else "merugikan" if gain < -0.005 else "netral"
        rows.append(f'<div class="row"><div class="lbl">{e(labels.get(part, part))}</div><div class="track">'
                    f'<div class="fill" style="width:{max(gain, 0) / top * 100:.0f}%"></div></div>'
                    f'<div class="val">{gain:+.3f}</div><div class="why">{verdict}</div></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


def page_eval() -> None:
    prefs = load_preferences()
    pid = prefs["profile"]["id"]
    labels = db.labels_for(conn, pid)
    header("Labeling & evaluasi", f"Labeli lowongan untuk profil {prefs['profile'].get('label', pid)}, lalu ukur "
                                  "seberapa bagus ranking Offerpath dibanding metode lain.")
    mode = db.label_split(conn, pid)
    sc = db.split_counts(conn, pid)
    n_dev, n_test = sum(sc["dev"].values()), sum(sc["test"].values())
    pos = lambda c: c[1] + c[2]  # noqa: E731
    stats([("Dev set", str(n_dev), f"{pos(sc['dev'])} relevan · dipakai untuk memperbaiki aturan"),
           ("Test set", str(n_test), f"{pos(sc['test'])} relevan · untuk angka resmi"),
           ("Label baru masuk ke", "Test" if mode == "test" else "Dev",
            "dev set sudah dibekukan" if mode == "test" else "dev set masih terbuka")])
    if mode == "dev" and n_dev >= 30:
        with st.container(border=True):
            st.html('<div class="note"><b>Bekukan dev set?</b> Label yang sudah ada dipakai untuk mencari dan '
                    'memperbaiki masalah ranking. Supaya angka akhirnya jujur, perbaikan harus diuji pada label '
                    'yang belum pernah dilihat. Setelah dibekukan, semua label baru masuk ke test set.</div>')
            if st.button("Bekukan dev set", icon=":material/lock:"):
                db.freeze_dev_set(conn, pid)
                st.rerun()
    st.write("")
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        skipped = st.session_state.setdefault("skipped", set())
        queue = [r for r in evaluate.label_queue(conn, pid, limit=len(skipped) + 1) if r["id"] not in skipped]
        with st.container(border=True):
            if not queue:
                st.html('<div class="empty">Tidak ada lowongan yang perlu dilabeli lagi.</div>')
            else:
                j = queue[0]
                srcs = ", ".join(sources_text(j["sources"]))
                st.html(f'<div class="eyebrow">Lowongan berikutnya · skor disembunyikan supaya penilaianmu '
                        f'tidak terpengaruh</div><div class="eyebrow" style="margin-top:12px">{e(j["company"])}</div>'
                        f'<p class="detail-title">{e(j["title"])}</p><div class="job-meta">'
                        f'{e(j["location"] or "Lokasi tidak disebut")} · {e(srcs)}'
                        f'{" · " + e(j["salary_text"]) if j["salary_text"] else ""}</div>')
                desc = (j["description"] or "").strip()
                st.markdown(desc[:700] + ("…" if len(desc) > 700 else "") if desc else "_Tidak ada deskripsi._")
                if len(desc) > 700:
                    with st.expander("Deskripsi lengkap"):
                        st.markdown(desc)
                if j["url"]:
                    st.link_button("Buka lowongan", j["url"], icon=":material/open_in_new:")
                b1, b2, b3, b4 = st.columns([1.15, 1, 1, .8])
                for col, (val, text) in zip((b1, b2, b3), db.LABELS.items()):
                    col.button(text, key=f"q{val}", type="primary" if val == 2 else "secondary",
                               use_container_width=True, on_click=_save_label, args=(j["id"], "queue", val))
                if b4.button("Lewati", use_container_width=True):
                    skipped.add(j["id"])
                    st.rerun()
        done, target = (n_test, LABEL_TARGET["test"]) if mode == "test" else (n_dev, LABEL_TARGET["dev"])
        st.progress(min(done / target, 1.0),
                    text=f"{'Test' if mode == 'test' else 'Dev'} set: {done}/{target} label · sekitar "
                         f"{max(target - done, 0) * 8 // 60} menit lagi")
        with st.expander("Lebih suka labeling di Excel?"):
            st.html('<div class="note">Unduh lembar berisi lowongan dari antrean (sudah tersebar di semua rentang '
                    'skor). Isi kolom <b>label</b> dengan 2 = cocok banget, 1 = lumayan, 0 = tidak cocok; '
                    'baris kosong dilewati. Simpan tetap sebagai CSV, lalu upload di sini.</div>')
            st.download_button("Unduh lembar label (CSV)",
                               evaluate.export_label_sheet(conn, pid, LABEL_TARGET[mode]),
                               file_name=f"offerpath-label-{pid}.csv", mime="text/csv",
                               icon=":material/download:", use_container_width=True)
            up = st.file_uploader("Upload CSV yang sudah diisi", type=["csv"], key="label_csv")
            if up is not None and st.button("Impor label", use_container_width=True):
                res = evaluate.import_label_sheet(conn, pid, up.getvalue().decode("utf-8-sig", errors="replace"))
                st.toast(f"{res['saved']} label tersimpan, {res['skipped']} kosong dilewati")
                for err in res["errors"][:5]:
                    st.warning(err)

    with right, st.container(border=True):
        cov = evaluate.label_coverage(conn, pid)
        top = max((c["labeled"] for c in cov), default=0) or 1
        rows = "".join(f'<div class="row"><div class="lbl">Skor {e(c["range"])}</div><div class="track"><div '
                       f'class="fill" style="width:{c["labeled"] / top * 100:.0f}%"></div></div>'
                       f'<div class="val">{c["labeled"]}</div></div>' for c in cov)
        st.html('<div class="eyebrow">Sebaran label per rentang skor</div><div class="note" style="margin-top:4px">'
                'Antrean mengambil lowongan bergantian dari tiap seperlima rentang skor, jadi lowongan berskor '
                f'rendah juga ikut dinilai. Tanpa ini hasil evaluasi bias ke atas.</div><div class="bars">{rows}</div>')

    st.write("")
    st.html('<div class="op-head" style="margin-top:.6rem"><h1 style="font-size:1.25rem">Hasil evaluasi</h1>'
            '<p>NDCG@10: seberapa bagus 10 teratas diurutkan menurut labelmu (1.00 = sempurna). '
            'Garis abu-abu = interval kepercayaan 95% dari bootstrap.</p></div>')
    sizes = {"test": n_test, "dev": n_dev, "all": n_dev + n_test}
    options = [s for s in ("test", "dev", "all") if sizes[s]] or ["dev"]
    split = st.segmented_control("Set yang dievaluasi", options, default=options[0], format_func=SPLIT_LABEL.get,
                                 key="eval_split") or options[0]
    runs = [r for r in db.eval_runs(conn, pid) if json.loads(r["results"]).get("split", "all") == split]
    c1, c2 = st.columns([1, 3])
    if c1.button("Jalankan evaluasi", type="primary", use_container_width=True, disabled=sizes[split] < 10,
                 icon=":material/analytics:"):
        with st.spinner("Menghitung metrik…"):
            evaluate.evaluate(conn, pid, split=None if split == "all" else split)
        st.rerun()
    if sizes[split] < 10:
        c2.html('<div class="note" style="padding-top:8px">Butuh minimal 10 label di set ini.</div>')
    if split == "dev":
        st.caption("Dev set sudah dipakai untuk memperbaiki aturan, jadi angkanya optimistis. "
                   "Pakai test set untuk angka yang dilaporkan.")
    if not runs:
        return
    res = json.loads(runs[-1]["results"])
    c2.html(f'<div class="note" style="padding-top:8px">Terakhir dijalankan {e(runs[-1]["created_at"][:16].replace("T", " "))}'
            f' UTC · {res["n"]} label · {len(runs)} kali dijalankan</div>')
    for n in res["notes"]:
        st.caption(n)
    m1, m2 = st.columns([1.25, 1], gap="large")
    with m1, st.container(border=True):
        st.html(f'<div class="eyebrow">Perbandingan ranker · NDCG@{res["k"]}</div>{metric_rows(res)}')
        if res.get("ltr_vs_rules"):
            d = res["ltr_vs_rules"]
            st.html(f'<div class="note">LTR vs aturan manual (paired bootstrap): ΔNDCG {d["mean"]:+.3f}, '
                    f'95% CI {d["ci"][0]:+.3f} s/d {d["ci"][1]:+.3f}; LTR lebih baik di '
                    f'{d["p_better"]:.0%} resample.</div>')
    with m2, st.container(border=True):
        st.html('<div class="eyebrow">Ablation · kontribusi tiap komponen skor</div><div class="note" '
                'style="margin-top:4px">Turunnya NDCG kalau satu komponen dimatikan. Positif = komponen itu '
                f'membantu ranking.</div>{ablation_rows(res)}')
    if len(runs) > 1:
        hist = pd.DataFrame([{"run": i + 1, "ndcg": json.loads(r["results"])["rankers"].get("rules", {}).get("ndcg")}
                             for i, r in enumerate(runs)]).dropna()
        with st.container(border=True):
            st.html(f'<div class="eyebrow">NDCG@10 rules dari waktu ke waktu · {e(SPLIT_LABEL[split])}</div>')
            fig = go.Figure(go.Scatter(x=hist["run"], y=hist["ndcg"], mode="lines+markers",
                                       line=dict(color="#2563EB", width=2), marker=dict(size=8),
                                       hovertemplate="Run %{x}: %{y:.3f}<extra></extra>"))
            fig.update_layout(xaxis=dict(title="Run ke-", dtick=1, showgrid=False),
                              yaxis=dict(range=[0, 1.02], gridcolor="#EEF2F8", title=None))
            st.plotly_chart(plot_style(fig, 220), use_container_width=True, config={"displayModeBar": False})
    ltr_panel(pid)
    with st.expander("Lihat sebagai tabel / markdown untuk README"):
        st.code(evaluate.to_markdown(res), language="markdown")


# ------------------------------------------------------------------- profil
def page_profil() -> None:
    prefs = load_preferences()
    meta = prefs["profile"]
    header("Profil & CV", "Profil menentukan role, kata kunci pencarian, skill, dan bonus karier yang dipakai untuk "
                          "menilai setiap lowongan. Ganti profil di sidebar, atau buat profil sendiri dari CV.")
    left, right = st.columns([1, 1.1], gap="large")

    with left, st.container(border=True):
        roles = "".join(f'<div class="row"><div class="lbl">{e(r["label"])}</div><div class="track"><div class="fill" '
                        f'style="width:{r["fit"] * 100:.0f}%"></div></div><div class="val">{r["fit"]:.2f}</div></div>'
                        for r in prefs["roles"])
        signals = "".join(chip(f'{g["label"]} · {g["points"]:.2f}') for g in prefs["goal"]["signals"])
        careers = prefs.get("careers", {}).get("boards", {})
        n_boards = sum(len(v) for v in careers.values())
        st.html(
            f'<div class="eyebrow">Profil aktif</div><p class="detail-title">{e(meta.get("label", meta["id"]))}</p>'
            f'<div class="job-meta">{e(meta.get("description", ""))}</div>'
            f'<div class="side-label" style="color:var(--muted)">Kata kunci pencarian</div>'
            f'<div class="chips">{"".join(chip(t, "blue") for t in prefs["search"]["terms"])}</div>'
            f'<div class="side-label" style="color:var(--muted)">Role target &amp; bobot</div><div class="bars">{roles}</div>'
            f'<div class="side-label" style="color:var(--muted)">Skill yang dicocokkan</div>'
            f'<div class="chips">{"".join(chip(s) for s in prefs["my_skills"])}</div>'
            f'<div class="side-label" style="color:var(--muted)">{e(prefs["goal"]["label"])}</div>'
            f'<div class="chips">{signals or chip("—")}</div>'
            f'<div class="side-label" style="color:var(--muted)">Career page dipantau</div>'
            f'<div class="note">{n_boards} perusahaan' + (f' — {e(", ".join(n if isinstance(n, str) else n["name"] for v in careers.values() for n in v.values()))}'
                                                         if n_boards else "") + '</div>')
        tg = bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))
        cv_saved = cover_letter.load_cv() is not None
        st.html('<div class="side-label" style="color:var(--muted)">Otomatisasi</div><div class="chips">'
                + chip("Telegram aktif" if tg else "Telegram belum diatur", "ok" if tg else "")
                + chip("CV tersimpan untuk cover letter" if cv_saved else "CV belum disimpan", "ok" if cv_saved else "")
                + '</div><div class="note">Jalankan <code>offerpath daily</code> tiap pagi (lihat '
                  '<code>scripts/schedule-windows.ps1</code>) untuk fetch otomatis + ringkasan lowongan grade A '
                  'ke Telegram.</div>')
        if tg and st.button("Kirim pesan uji ke Telegram", icon=":material/send:"):
            try:
                notify.send("Offerpath terhubung ✅")
                st.toast("Terkirim")
            except Exception as err:
                st.error(str(err))

    with right:
        with st.container(border=True):
            st.html('<div class="eyebrow">Buat profil dari CV</div><div class="note" style="margin:4px 0 6px">'
                    'Upload CV, lalu sistem menyusun role target, skill, kata kunci pencarian dan bonus karier yang '
                    'cocok. Kamu bisa mengedit hasilnya sebelum disimpan.</div>')
            up = st.file_uploader("CV (PDF, DOCX, atau TXT)", type=["pdf", "docx", "txt"])
            goal = st.text_input("Tujuan karier (opsional)",
                                 placeholder="mis. jadi Data Engineer di perusahaan global dalam 2 tahun")
            if os.getenv("GEMINI_API_KEY"):
                st.caption("Teks CV dikirim ke Gemini API untuk dianalisis. Nama, kontak, dan alamat tidak ikut "
                           "disimpan; profil hanya disimpan lokal di `data/profiles/`.")
            else:
                st.caption("`GEMINI_API_KEY` belum diisi, jadi profil dibuat dengan pencocokan skill sederhana "
                           "(memilih preset terdekat). Isi key di `.env` untuk hasil yang jauh lebih personal.")
            keep_cv = st.checkbox("Simpan teks CV secara lokal (`data/cv.txt`) untuk draf cover letter", value=True)
            if st.button("Analisis CV", type="primary", disabled=up is None, icon=":material/auto_awesome:"):
                try:
                    text = cv_profile.read_cv(up.getvalue(), up.name)
                except ValueError as err:
                    st.error(str(err))
                else:
                    with st.spinner("Membaca CV dan menyusun profil…"):
                        st.session_state.cv_draft, st.session_state.cv_method = cv_profile.generate_profile(text, goal)
                    if keep_cv:
                        cover_letter.save_cv(up.getvalue(), up.name)
                        st.toast("CV disimpan lokal untuk cover letter")

        draft = st.session_state.get("cv_draft")
        if draft:
            with st.form("save_profile", border=True):
                st.html(f'<div class="eyebrow">Hasil analisis · {e(st.session_state.cv_method)}</div>'
                        f'<div class="note">{e(draft["profile"]["description"])} · mencari: '
                        f'{"magang" if draft["profile"]["looking_for"] == "internship" else "kerja full-time"}</div>')
                label = st.text_input("Nama profil", draft["profile"]["label"])
                terms = st.text_area("Kata kunci pencarian (satu per baris)", "\n".join(draft["search"]["terms"]),
                                     height=130)
                skills = st.text_area("Skill (pisahkan dengan koma)", ", ".join(draft["my_skills"]), height=90)
                roles_df = st.data_editor(
                    pd.DataFrame(draft["roles"])[["label", "pattern", "fit"]], hide_index=True, num_rows="dynamic",
                    use_container_width=True,
                    column_config={"label": "Role", "pattern": "Kata kunci di judul (pisahkan dengan |)",
                                   "fit": st.column_config.NumberColumn("Bobot", min_value=0.0, max_value=1.0,
                                                                        step=0.05)})
                if st.form_submit_button("Simpan & aktifkan", type="primary", use_container_width=True):
                    roles = [{"label": str(r.label), "pattern": str(r.pattern).strip().lower(), "fit": float(r.fit)}
                             for r in roles_df.dropna().itertuples() if str(r.pattern).strip()]
                    bad = [r["label"] for r in roles if not _valid_regex(r["pattern"])]
                    if bad or not roles:
                        st.error("Kata kunci role tidak valid: " + ", ".join(bad) if bad else "Isi minimal satu role.")
                    else:
                        draft = {**draft, "profile": {**draft["profile"], "label": label},
                                 "search": {"terms": [x.strip() for x in terms.splitlines() if x.strip()]},
                                 "my_skills": [x.strip().lower() for x in skills.split(",") if x.strip()],
                                 "roles": roles}
                        path = config.save_user_profile(label, draft)
                        config.set_active_profile(path.stem)
                        n_rescored = pipeline.rescore_all(conn)
                        del st.session_state["cv_draft"]
                        st.toast(f"Profil '{label}' aktif · {n_rescored} lowongan dinilai ulang")
                        st.rerun()
            if st.button("Buang hasil", use_container_width=True):
                del st.session_state["cv_draft"]
                st.rerun()


def _valid_regex(pattern: str) -> bool:
    try:
        re.compile(pattern)
        return True
    except re.error:
        return False


{"radar": page_radar, "sosmed": page_sosmed, "tracker": page_tracker, "analitik": page_analitik,
 "eval": page_eval, "profil": page_profil}[page]()
