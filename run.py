import argparse
import json
import pathlib
import uuid

from dotenv import load_dotenv

load_dotenv()
from langgraph.types import Command  # noqa: E402

from scout.graph import build  # noqa: E402
from scout.render import to_markdown  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--save", help="folder to save brief.json / brief.md / questions.json")
    a = ap.parse_args()
    app = build()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}  # same thread_id => resume same run
    res = app.invoke({"raw_request": a.request}, cfg)
    while res.get("__interrupt__"):
        qs = res["__interrupt__"][0].value["questions"]
        print("\nA few questions before I search:")
        ans = [input(f"{i + 1}. {q}\n> ") for i, q in enumerate(qs)]
        res = app.invoke(Command(resume=ans), cfg)
    md = to_markdown(res["brief"], res["request"])
    print("\n" + md)
    if a.save:
        d = pathlib.Path(a.save)
        d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(json.dumps(res["brief"], indent=2))
        (d / "brief.md").write_text(md)
        (d / "questions.json").write_text(json.dumps(res.get("qa", []), indent=2))


if __name__ == "__main__":
    main()
