import argparse


class Parser:
    def __init__(self):
        parser = argparse.ArgumentParser(description="Run one FlatLand experiment.")
        parser.add_argument("--gpu", default="0")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--model", choices=["flatland"], default="flatland")
        parser.add_argument("--dataset", required=True)
        parser.add_argument("--mode", choices=["disjoint"], default="disjoint")
        parser.add_argument("--data-root", default="datasets")
        parser.add_argument("--output-root", default="logs")
        parser.add_argument("--curvature-cache", default="configs/initial_curvature.json")

        parser.add_argument("--n-workers", type=int, default=10)
        parser.add_argument("--n-clients", type=int, required=True)
        parser.add_argument("--n-rnds", type=int, required=True)
        parser.add_argument("--n-eps", type=int, required=True)
        parser.add_argument("--frac", type=float, default=1.0)
        parser.add_argument("--n-dims", type=int, default=128)
        parser.add_argument("--lr", type=float, required=True)
        parser.add_argument("--loc-l2", type=float, default=0.0)
        parser.add_argument("--fname", default="flatland")

        parser.add_argument("--optimizer", choices=["adam"], default="adam")
        parser.add_argument(
            "--learnable-k",
            "--learnable_k",
            dest="learnable_k",
            type=int,
            choices=[0, 1],
            default=1,
        )
        parser.add_argument("--classifier", choices=["tan"], default="tan")
        parser.add_argument("--lss-func", "--lss_func", dest="lss_func", choices=["CELoss"], default="CELoss")
        parser.add_argument("--rescale", type=int, choices=[0, 1], default=0)
        parser.add_argument("--bc", type=float, required=True)
        parser.add_argument("--csv", type=int, choices=[0, 1], default=1)
        parser.add_argument("--summary", type=int, choices=[0, 1], default=1)
        self.parser = parser

    def parse(self):
        args = self.parser.parse_args()
        if args.n_workers < 1 or args.n_clients < 1 or args.n_rnds < 1 or args.n_eps < 1:
            self.parser.error("worker, client, round, and epoch counts must be positive")
        if not 0 < args.frac <= 1:
            self.parser.error("--frac must be in (0, 1]")
        if args.loc_l2 < 0:
            self.parser.error("--loc-l2 must be non-negative")
        return args
