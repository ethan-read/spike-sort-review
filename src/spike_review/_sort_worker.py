"""Run a packaged Combinato stage with isolated options and working directory."""

import sys

if __name__ == "__main__":
    from combinato import options

    binary, features, distance, stage = sys.argv[1:5]
    options.update(
        ClusterPath=binary,
        ShowSPCOutput=True,
        nFeatures=int(features),
        MaxDistMatchGrouping=float(distance),
    )
    sys.argv = [stage, *sys.argv[5:]]
    if stage == "prepare":
        from combinato.cluster.prepare import parse_arguments as run
    elif stage == "cluster":
        from combinato.cluster.cluster import argument_parser as run
    elif stage == "combine":
        from combinato.cluster.concatenate import parse_args as run
    else:
        raise ValueError("Unknown stage")
    run()
