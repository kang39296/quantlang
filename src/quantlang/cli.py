import argparse
from . import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["preflight", "access", "prepare", "prompts", "smoke", "infer", "pilot-report", "freeze", "context", "review", "paraphrase-prompts", "analyze", "paper", "audit"])
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--precision", choices=["fp16", "nf4", "fp4"], default="fp16")
    p.add_argument("--split", choices=["pilot", "main", "context", "paraphrase", "second", "second_context"], default="pilot")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--force-smoke", action="store_true", help="Explicitly repeat an already passed scoring/memory smoke")
    p.add_argument("--scope", choices=["pilot", "main", "context", "paraphrase", "all"], default="main")
    p.add_argument("--review-mode", choices=["human", "ai"], default="human",
                   help="Explicit evidence source when freezing paraphrase inputs; AI mode requires completed independent review")
    args = p.parse_args()
    if args.stage == "preflight":
        from .environment import preflight
        preflight()
    elif args.stage == "access":
        from .data import access
        access()
    elif args.stage == "prepare":
        from .data import prepare
        prepare()
    elif args.stage == "prompts":
        from .prompts import build_original
        build_original(args.model)
    elif args.stage in ["smoke", "infer"]:
        from .inference import run, smoke
        (smoke if args.stage == "smoke" else run)(args)
    elif args.stage in ["context", "review", "paraphrase-prompts"]:
        from .interventions import build_context, prepare_review, build_paraphrase
        if args.stage == "paraphrase-prompts":
            build_paraphrase(args.model, review_mode=args.review_mode)
        else:
            {"context":build_context, "review":prepare_review}[args.stage](args.model)
    else:
        from .analysis import dispatch
        dispatch(args)


if __name__ == "__main__":
    main()
