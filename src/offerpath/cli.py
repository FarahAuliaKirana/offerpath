"""`offerpath` command line — handy for Task Scheduler / cron jobs."""
from __future__ import annotations

import argparse
import json
import sys

import yaml

from . import config, cv_profile, db, pipeline
from .models import STATUS_LABEL
from .scoring import FLAG_LABEL, grade

SOURCES = ["jobspy", "kalibrr", "glints", "dealls", "careers"]


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="offerpath", description="Find, rank and track AI/ML internship applications.")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="pull new jobs from every enabled source")
    f.add_argument("--source", action="append", choices=SOURCES, help="only these sources (repeatable)")
    f.add_argument("--term", action="append", help="override search terms (repeatable)")
    f.add_argument("--location", action="append", help="override JobSpy locations (repeatable)")
    f.add_argument("--results", type=int, help="results per query")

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
    elif args.cmd == "reminders":
        items = pipeline.reminders(conn)
        print("\n".join(f"• {i['company']} — {i['title']}: {i['text']}" for i in items) or "nothing due 🎉")
    elif args.cmd == "rescore":
        print(f"{pipeline.rescore_all(conn)} jobs re-scored")


if __name__ == "__main__":
    main()
