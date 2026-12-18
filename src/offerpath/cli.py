"""`offerpath` command line — handy for Task Scheduler / cron jobs."""
from __future__ import annotations

import argparse
import json
import sys

import yaml

from . import config, cover_letter, cv_profile, db, evaluate, ltr, notify, pipeline
from .models import STATUS_LABEL
from .scoring import FLAG_LABEL, grade

SOURCES = ["jobspy", "kalibrr", "glints", "dealls", "careers"]


def _scheduler(at: str, min_score: float) -> None:
    """Sleep until `at` (local time), run fetch + digest, repeat. A failed run is logged and
    the loop carries on to the next day; a container restart just resumes waiting."""
    import time
    from datetime import datetime, timedelta

    hh, mm = map(int, at.split(":"))
    while True:
        now = datetime.now()
        nxt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if nxt <= now:
            nxt += timedelta(days=1)
        print(f"next run {nxt:%Y-%m-%d %H:%M}", flush=True)
        time.sleep((nxt - now).total_seconds())
        try:
            conn = db.connect()
            stats = pipeline.run_fetch(conn)
            res = notify.run(conn, min_score)
            print(f"{datetime.now():%Y-%m-%d %H:%M} fetched {stats.get('fetched', 0)}, new {stats.get('new', 0)}, "
                  f"errors {len(stats['errors'])}; openings {res['openings']}, sent {res['sent']}", flush=True)
            conn.close()
        except Exception as err:  # keep the scheduler alive
            print(f"run failed: {type(err).__name__}: {err}", flush=True)


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="offerpath", description="Find, rank and track AI/ML internship applications.")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="pull new jobs from every enabled source")
    f.add_argument("--source", action="append", choices=SOURCES, help="only these sources (repeatable)")
    f.add_argument("--term", action="append", help="override search terms (repeatable)")
    f.add_argument("--location", action="append", help="override JobSpy locations (repeatable)")
    f.add_argument("--results", type=int, help="results per query")
    cvp = sub.add_parser("cv", help="store your CV locally (data/cv.txt) for cover letters")
    cvs = cvp.add_subparsers(dest="cvcmd", required=True)
    cvset = cvs.add_parser("set")
    cvset.add_argument("file")
    lt = sub.add_parser("letter", help="draft a cover letter from your CV and audit it for made-up claims")
    lt.add_argument("job_id")
    lt.add_argument("--lang", choices=["en", "id"], default="en")
    lt.add_argument("--no-llm", action="store_true")
    le = sub.add_parser("letter-eval", help="mutation-test the cover-letter guardrail")
    le.add_argument("-n", type=int, default=40)
    dbp = sub.add_parser("db", help="database utilities")
    dbs = dbp.add_subparsers(dest="dbcmd", required=True)
    mig = dbs.add_parser("migrate", help="copy every row from one database into another (SQLite → Postgres)")
    mig.add_argument("--from", dest="src", default=str(config.DEFAULT_DB), help="source (SQLite path or URL)")
    mig.add_argument("--to", dest="dst", help="target, default $DATABASE_URL")
    dbs.add_parser("info", help="which database is in use and how many rows it holds")
    sch = sub.add_parser("scheduler", help="run `daily` every day at a fixed local time (for Docker)")
    sch.add_argument("--at", default="07:30", help="HH:MM in the container's TZ")
    sch.add_argument("--min-score", type=float, default=75)
    dl = sub.add_parser("daily", help="fetch everything, then send the Telegram digest (for Task Scheduler / cron)")
    dl.add_argument("--min-score", type=float, default=75, help="announce openings at or above this score")
    dl.add_argument("--dry-run", action="store_true", help="print the digest instead of sending it")
    dl.add_argument("--no-fetch", action="store_true")
    nt = sub.add_parser("notify", help="Telegram digest: send now, preview, or find your chat id")
    nts = nt.add_subparsers(dest="ncmd", required=True)
    ns = nts.add_parser("send")
    ns.add_argument("--min-score", type=float, default=75)
    ns.add_argument("--dry-run", action="store_true")
    nts.add_parser("chat-id", help="message your bot first, then run this to get TELEGRAM_CHAT_ID")
    nts.add_parser("test", help="send a short test message")

    a = sub.add_parser("add", help="add a job from a social-media post (stdin or --file)")
    a.add_argument("--file")
    a.add_argument("--source", default="instagram")
    a.add_argument("--url", default="")

    ls = sub.add_parser("list", help="best-ranked jobs")
    ls.add_argument("--min", type=float, default=0)
    ls.add_argument("-n", type=int, default=25)

    sh = sub.add_parser("show", help="score breakdown + history of one job")
    sh.add_argument("job_id")

    st = sub.add_parser("status", help="move an application to a new stage")
    st.add_argument("job_id")
    st.add_argument("status", choices=list(STATUS_LABEL))
    st.add_argument("--note", default="")

    pr = sub.add_parser("profile", help="list / switch profiles, or build one from a CV")
    prs = pr.add_subparsers(dest="pcmd", required=True)
    prs.add_parser("list")
    use = prs.add_parser("use")
    use.add_argument("profile_id")
    fc = prs.add_parser("from-cv")
    fc.add_argument("file")
    fc.add_argument("--goal", default="")
    fc.add_argument("--save", action="store_true", help="save to data/profiles and activate it")

    lb = sub.add_parser("label", help="label jobs for evaluation, or move labels in/out of a CSV (Excel)")
    lbs = lb.add_subparsers(dest="lcmd", required=True)
    one = lbs.add_parser("set", help="label one job: 0 not relevant, 1 okay, 2 very relevant")
    one.add_argument("job_id")
    one.add_argument("label", type=int, choices=[0, 1, 2])
    ex = lbs.add_parser("export", help="write the next N queue items to a CSV with an empty label column")
    ex.add_argument("file")
    ex.add_argument("-n", type=int, default=150)
    im = lbs.add_parser("import", help="read labels back from a filled CSV")
    im.add_argument("file")
    lbs.add_parser("freeze", help="close the dev set: new labels become held-out test data")
    dd = sub.add_parser("dedupe", help="merge near-identical openings, or evaluate the matcher on labeled pairs")
    dds = dd.add_subparsers(dest="ddcmd", required=True)
    ddsc = dds.add_parser("scan", help="list duplicate records already stored (merge with --apply)")
    ddsc.add_argument("--apply", action="store_true")
    dde = dds.add_parser("export", help="write candidate pairs to a CSV to label (same_opening = 1/0)")
    dde.add_argument("file")
    ddv = dds.add_parser("eval", help="precision / recall of the matcher on a labeled CSV")
    ddv.add_argument("file")
    ddv.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ddv.add_argument("--errors", action="store_true", help="list every wrong decision")
    ddv.add_argument("--sure-only", action="store_true", help="skip pairs with a note in the `unsure` column")
    lr = sub.add_parser("ltr", help="learn component weights from your dev labels (pairwise, monotone)")
    lrs = lr.add_subparsers(dest="lcmd", required=True)
    lrt = lrs.add_parser("train")
    lrt.add_argument("--free", action="store_true", help="allow any sign (no monotonic constraint)")
    lrs.add_parser("show")
    ev = sub.add_parser("eval", help="evaluate ranking against your labels (NDCG, precision, AUC, ablation)")
    ev.add_argument("-k", type=int, default=10)
    ev.add_argument("--no-embeddings", action="store_true")
    ev.add_argument("--json", action="store_true")
    ev.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ev.add_argument("--cv-semantic", action="store_true", help="also rank by CV similarity (local embedding model)")
    sub.add_parser("reminders", help="follow-ups due today")
    sub.add_parser("rescore", help="re-score everything after editing the config or switching profile")

    args = p.parse_args(argv)
    conn = db.connect()

    if args.cmd == "fetch":
        overrides = {k: v for k, v in {"terms": args.term, "locations": args.location,
                                       "results_per_query": args.results}.items() if v}
        sources = {s: True for s in args.source} if args.source else None
        stats = pipeline.run_fetch(conn, on_progress=print, sources=sources, **overrides)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    elif args.cmd == "cv":
        with open(args.file, "rb") as fh:
            text = cover_letter.save_cv(fh.read(), args.file)
        print(f"saved {cover_letter.cv_path()} · {len(cover_letter.parse_cv(text))} evidence items")
    elif args.cmd == "letter":
        res = cover_letter.generate(conn, args.job_id, args.lang, use_llm=False if args.no_llm else None)
        print(res["letter"])
        print(f"\n# method: {res['method']} · guardrail: {'PASS' if res['report']['passed'] else 'FAIL'}")
        for i in res["report"]["issues"]:
            print(f"#   {i['type']}: {i['detail']}")
        for n in res["notes"]:
            print(f"# note: {n}")
    elif args.cmd == "letter-eval":
        res = cover_letter.guardrail_eval(conn, n_jobs=args.n)
        print(f"{res['n_letters']} clean letters · false-positive rate {res['false_positive_rate']:.2f}")
        for k, v in res["recall"].items():
            ex = res["examples"].get(k)
            print(f"  {k:20} caught {v:.0%}" + (f"   e.g. {ex['detail']}" if ex else ""))
    elif args.cmd == "db":
        if args.dbcmd == "info":
            print(f"backend: {db.backend(conn)}")
            for table in db.TABLES:
                print(f"  {table:14} {conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]}")
            return
        dst_url = args.dst or db.database_url()
        if not dst_url:
            sys.exit("Give --to postgresql://... or set DATABASE_URL")
        counts = db.copy_database(db.connect(args.src), db.connect(dst_url))
        print(json.dumps(counts, indent=2))
    elif args.cmd == "scheduler":
        _scheduler(args.at, args.min_score)
    elif args.cmd in ("daily", "notify"):
        if args.cmd == "notify" and args.ncmd == "chat-id":
            for cid, name in notify.chat_ids() or [("(none)", "send your bot a message first")]:
                print(f"{cid}\t{name}")
            return
        if args.cmd == "notify" and args.ncmd == "test":
            notify.send("Offerpath terhubung ✅ Ringkasan lowongan akan dikirim ke chat ini.")
            print("sent")
            return
        if args.cmd == "daily" and not args.no_fetch:
            stats = pipeline.run_fetch(conn, on_progress=print)
            print(f"fetched {stats.get('fetched', 0)}, new {stats.get('new', 0)}, errors {len(stats['errors'])}")
        res = notify.run(conn, args.min_score, args.dry_run)
        print(res["text"] or "nothing to announce" if args.dry_run else
              f"openings {res['openings']}, reminders {res['reminders']}, sent {res['sent']}")
    elif args.cmd == "add":
        text = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
        job_id, score, method = pipeline.add_post(conn, text, args.source, args.url)
        print(f"saved {job_id} — score {score['total']} (grade {grade(score['total'])[0]}) via {method}")
    elif args.cmd == "list":
        for r in db.list_jobs(conn, args.min)[: args.n]:
            status = f" [{STATUS_LABEL[r['app_status']]}]" if r["app_status"] else ""
            print(f"{r['score']:5.1f}  {r['id']}  {r['title'][:45]:45}  {r['company'][:22]:22}  "
                  f"{(r['location'] or '')[:22]:22} {r['sources']}{status}")
    elif args.cmd == "show":
        r = db.get_job(conn, args.job_id)
        if not r:
            sys.exit("not found")
        b = json.loads(r["breakdown"])
        letter, advice = grade(b["total"])
        print(f"{r['title']} @ {r['company']} — {r['location']}\n{r['url']}\nscore {b['total']} → {letter}: {advice}")
        for k, v in b["parts"].items():
            print(f"  {k:16} {v['score']:5.1f}  {v['reason']}")
        if b["flags"]:
            print("  flags:", ", ".join(FLAG_LABEL.get(f, f) for f in b["flags"]))
        for e in db.events_for(conn, args.job_id):
            print(f"  {e['created_at'][:10]}  {STATUS_LABEL[e['status']]}  {e['note'] or ''}")
    elif args.cmd == "status":
        pipeline.change_status(conn, args.job_id, args.status, args.note)
        print(f"ok → {STATUS_LABEL[args.status]}")
    elif args.cmd == "profile":
        if args.pcmd == "list":
            active = config.active_profile()
            for p in config.list_profiles():
                mark = "*" if p["id"] == active else " "
                print(f"{mark} {p['id']:24} {p['label']:28} {'(cv) ' if p['custom'] else ''}{p['description']}")
        elif args.pcmd == "use":
            config.set_active_profile(args.profile_id)
            print(f"active → {args.profile_id} · {pipeline.rescore_all(conn)} jobs re-scored")
        else:
            with open(args.file, "rb") as fh:
                text = cv_profile.read_cv(fh.read(), args.file)
            profile, method = cv_profile.generate_profile(text, args.goal)
            print(f"# method: {method}")
            print(yaml.safe_dump(profile, allow_unicode=True, sort_keys=False, width=120))
            if args.save:
                path = config.save_user_profile(profile["profile"]["label"], profile)
                config.set_active_profile(path.stem)
                print(f"saved {path} and activated · {pipeline.rescore_all(conn)} jobs re-scored")
    elif args.cmd == "label":
        pid = config.active_profile()
        if args.lcmd == "set":
            db.set_label(conn, args.job_id, pid, args.label, "cli")
            print(f"{args.job_id} → {db.LABELS[args.label]} ({pid})")
        elif args.lcmd == "freeze":
            print(f"dev set frozen with {db.freeze_dev_set(conn, pid)} labels; new labels go to the test set")
        elif args.lcmd == "export":
            with open(args.file, "w", encoding="utf-8", newline="") as fh:
                fh.write(evaluate.export_label_sheet(conn, pid, args.n))
            print(f"wrote {args.file} — fill the label column with 0, 1 or 2, then: offerpath label import {args.file}")
        else:
            with open(args.file, encoding="utf-8-sig") as fh:
                res = evaluate.import_label_sheet(conn, pid, fh.read())
            print(f"saved {res['saved']}, blank {res['skipped']}, errors {len(res['errors'])}")
            for err in res["errors"][:10]:
                print("  " + err)
    elif args.cmd == "dedupe":
        from . import dedupe
        if args.ddcmd == "export":
            pairs = dedupe.sample_pairs(conn)
            with open(args.file, "w", encoding="utf-8-sig", newline="") as fh:
                fh.write(dedupe.export_pairs(pairs))
            print(f"{len(pairs)} pairs → {args.file}. Fill same_opening with 1 (same opening) or 0.")
        elif args.ddcmd == "eval":
            with open(args.file, encoding="utf-8-sig") as fh:
                labels = dedupe.read_labels(fh.read())
            res = dedupe.evaluate(labels, None if args.split == "all" else args.split, args.sure_only)
            print(dedupe.to_markdown(res))
            if args.errors:
                for name, m in res["matchers"].items():
                    if name.startswith("fuzzy"):
                        for e in m["errors"]:
                            print("  " + " | ".join(e))
        else:
            pairs = dedupe.duplicate_pairs(conn)
            for keep, drop in pairs:
                k, d = db.get_job(conn, keep), db.get_job(conn, drop)
                done = dedupe.merge(conn, keep, drop) if args.apply else None
                flag = {True: "merged", False: "skipped (both tracked)", None: ""}[done]
                print(f"{k['company']}: {k['title']} [{k['location']}]  ←  {d['title']} [{d['location']}] {flag}")
            print(f"{len(pairs)} duplicate pairs" + ("" if args.apply else " (dry run; add --apply to merge)"))
    elif args.cmd == "ltr":
        pid = config.active_profile()
        m = ltr.train(conn, monotone=not args.free) if args.lcmd == "train" else ltr.load_model(conn, pid)
        if not m:
            print("no model yet: run `offerpath ltr train`")
            return
        print(f"profile {m['profile']} · {m['n_train']} dev labels · L2 {m['l2']} · monotone {m.get('monotone', True)}")
        print("cv NDCG@10 per L2: " + ", ".join(f"{k}: {v:.3f}" for k, v in m["cv_ndcg"].items()))
        for d in ltr.weight_table(m):
            print(f"  {d['feature']:22} {d['weight']:+.3f}")
        print("next: `offerpath eval --split test` compares it with the rules on held-out labels")
    elif args.cmd == "eval":
        res = evaluate.evaluate(conn, k=args.k, embeddings=False if args.no_embeddings else None,
                                split=None if args.split == "all" else args.split, cv_semantic=args.cv_semantic)
        print(json.dumps(res, indent=2) if args.json else evaluate.to_markdown(res))
        for note in res["notes"]:
            print(f"note: {note}", file=sys.stderr)
    elif args.cmd == "reminders":
        items = pipeline.reminders(conn)
        print("\n".join(f"• {i['company']} — {i['title']}: {i['text']}" for i in items) or "nothing due 🎉")
    elif args.cmd == "rescore":
        print(f"{pipeline.rescore_all(conn)} jobs re-scored")


if __name__ == "__main__":
    main()
