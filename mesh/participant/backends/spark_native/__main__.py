"""Packaged command delegates to the existing participant host when mounted."""
import argparse
import json


def main(argv=None):
    # inside a release bundle the native kernels are the release's artefacts and nothing compiles
    from mesh.participant.backends import kernel_artifacts
    kernel_artifacts.install()
    try:
        from mesh.node_supervisor.stack_dump import register_stack_dump_signal
        register_stack_dump_signal()
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--class-id', default='spark-gb10-128')
    parser.add_argument('--shape', default='fine3_f7168_k10')
    parser.add_argument('--role', default='learner')
    parser.add_argument('--optimized-recipe', action='store_true')
    parser.add_argument('--ordered-reductions', action='store_true')
    parser.add_argument('--trunk-authority', default=None)
    parser.add_argument('--accum-rows', type=int, default=1)
    parser.add_argument('--microbatch-rows', type=int, default=None)
    parser.add_argument('--plan', action='store_true')
    args, host_argv = parser.parse_known_args(argv)
    from mesh.participant.backends import spark
    command = spark.hardware_argv(
        args.class_id, args.shape, args.role,
        optimized_recipe=bool(args.optimized_recipe),
        ordered_reductions=bool(args.ordered_reductions),
        trunk_authority=args.trunk_authority,
        accum_rows=int(args.accum_rows),
        microbatch_rows=args.microbatch_rows,
    )
    from .package import source_manifest
    from mesh.runtime import fleet_provider
    host = getattr(fleet_provider, 'run_spark_backend', None)
    if args.plan or not callable(host):
        print(json.dumps(dict(status='INCOMPLETE', acceptance_pass=False,
            command=command, source=source_manifest(),
            missing=[] if callable(host) else ['backendmount: fleet_provider.run_spark_backend'],
            native_execution='pending coordinator slot and gate-proven integrated M1'), sort_keys=True))
        return 3
    host_argv = ['--shape', args.shape, *host_argv]
    if args.optimized_recipe:
        host_argv = ['--optimized-recipe', *host_argv]
    if args.ordered_reductions:
        host_argv = ['--ordered-reductions', *host_argv]
    if args.trunk_authority is not None:
        host_argv = ['--trunk-authority', args.trunk_authority, *host_argv]
    if int(args.accum_rows) > 1:
        host_argv = ['--accum-rows', str(int(args.accum_rows)), *host_argv]
    if args.microbatch_rows is not None:
        host_argv = ['--microbatch-rows', str(int(args.microbatch_rows)), *host_argv]
    return host(backend_api=spark, argv=host_argv)


if __name__ == '__main__':
    raise SystemExit(main())
