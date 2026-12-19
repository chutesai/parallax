"""Isolated first-order Apple learner driver with explicit evaluation boundaries.

Never wrap this callable in value_and_grad/custom_function/checkpoint. It is a
replacement for the outer value_and_grad call, not a differentiable primitive.
Each local VJP RETURNS before evaluation, leaving MLX's RetainGraph scope.
The native64-row recipe passed the reduced exactness gate and full T256
save/resume. Larger-sequence and optional recipe changes require their own gates.

Mac-lane copy (fine3_f7168_k10): HYBRID_SHA256 re-pinned to this tree's
hybrid.py (shared-expert / tied-head / recurrent-docmask deltas; the extracted
layer body carries the shared expert with it), and the head is the tied
embedding: staged_head's gradient is held aside and added to the embedding
scatter gradient at the end, matching native value_and_grad on a tied head.
"""
import ast
import copy
import hashlib
import os
from pathlib import Path

HYBRID_SHA256 = '0a0bd379f3c8dcfacad42f003d9a22515ed0c6d06e7970f2cb10609dd81e9c80'


def extracted_factory(source):
    """Compile the exact pinned nested layer body, without handwritten math."""
    if hashlib.sha256(source).hexdigest() != HYBRID_SHA256:
        raise ValueError('Selected hybrid.py changed; re-review staged extraction')
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AppleHybrid')
    hidden = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'hidden')
    bodies = [n for n in ast.walk(hidden) if isinstance(n, ast.FunctionDef) and n.name == 'body']
    if len(bodies) != 1:
        raise ValueError('Expected exactly one selected layer body')
    factory = ast.parse('def _factory(self, step, i, kind):\n    pass\n').body[0]
    factory.body = [copy.deepcopy(bodies[0]), ast.Return(value=ast.Name(id='body', ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[factory], type_ignores=[]))
    return module, bodies[0]


def boundary_plan(pattern, block):
    """Pure-Python BAR DAG, also used by the independent CPU adjoint proof."""
    if not pattern or any(k not in 'RW*E' for k in pattern) or type(block) is not int or block < 1:
        raise ValueError('Invalid staged architecture/block')
    sources, partial, records = [0], None, []
    for i, kind in enumerate(pattern):
        out = i+1
        inputs = sources+([] if partial is None else [partial])
        records.append(dict(layer=i, kind=kind, inputs=tuple(inputs), partial=partial, out=out))
        partial = out
        if (i+1) % block == 0 or i+1 == len(pattern):
            sources.append(partial)
            partial = None
    return records, tuple(sources)


def staged_value_and_grad(model, params, ids, labels, step=0, *, guard=lambda: None, trace=None):
    """Return ((loss, router_targets), grads), matching the selected loop API.

    Parameters/router state remain immutable. The caller alone clips/updates,
    commits router targets and advances its StepLedger, once per productive step.
    `trace` receives metadata only after completed forward/backward boundaries.
    """
    import mlx.core as mx
    import hybrid
    from staged_head import value_and_grad as head_value_and_grad
    bar_fn = hybrid.bar
    if getattr(model, 'bar_backend', 'native') == 'fused':
        from bar_fused import bar as bar_fn
    elif getattr(model, 'bar_backend', 'native') == 'native-order-fused':
        from bar_fused_v5 import bar as bar_fn
    elif getattr(model, 'bar_backend', 'native') == 'native-order-fused-v6':
        from bar_fused_v6 import bar as bar_fn
    # iter16: saved BAR statistics on the v7 kernels (bar_saved_stats,
    # copied from the source learner's macos27/bar_saved_stats). The
    # forward capture retains the five small statistics
    # (q/denominator/radius/scores/weights) the v7 backward would
    # otherwise recompute, and the backward calls that v7 backward
    # directly instead of mx.vjp(local_bar) -- which today also replays
    # the BAR forward. v7's forward is v6's forward verbatim, so h is
    # unchanged. bar_fn stays v6 for the calls outside the saved scope
    # (1-source layer 0, 10-source layers 41-43, the final head BAR).
    use_saved_bar = getattr(model, 'bar_backend', 'native') == 'native-order-fused-v7-saved'
    if use_saved_bar:
        from bar_fused_v6 import bar as bar_fn
        from bar_saved_stats import capture as bar_capture
    # iter17: same saved-BAR path, but the forward capture computes
    # denominator/radius/scores in one fused RMS/score Metal kernel
    # (bar_rms_scores, copied from the source learner's
    # macos27/bar_rms_scores; bit-exact component gate, capture+VJP
    # 1.21-1.31x). The statistics dict, SavedBAR cache and v7 backward
    # are identical to the iter16 path; only the capture's statistic
    # computation changes.
    if getattr(model, 'bar_backend', 'native') == 'native-order-fused-v7-saved-rms':
        use_saved_bar = True
        from bar_fused_v6 import bar as bar_fn
        from bar_rms_scores import capture as bar_capture
    # iter18: iter17 capture plus the fused da product/reduction in
    # the saved v7 backward (bar_da_fused, copied from the source
    # learner's macos27/bar_da_fused; bit-exact component gate,
    # capture+VJP -6..12% at S>=2). The FP32 [S,T,D] product
    # temporary disappears; statistics, cache lifecycle and the
    # fallback path are identical to iter17.
    if getattr(model, 'bar_backend', 'native') == 'native-order-fused-v7-saved-rms-da':
        use_saved_bar = True
        from bar_fused_v6 import bar as bar_fn
        from bar_da_fused import capture as bar_capture
    # iter109: saved GDN scan states for the R bodies (gdn_saved_layer,
    # ported from the source learner's qualified macos27 candidate).
    # Capture retains the evaluated chunk states/innovations of each
    # docmask segment's Metal scan; the backward runs the identical
    # whole-body mx.vjp graph with only the scan's propagation replay
    # replaced by the saved data (bit-identical gradients by the
    # source gate). Projection replay is unchanged.
    use_saved_gdn = getattr(model, 'save_gdn_activations', False)
    if use_saved_gdn:
        from gdn_saved_layer import capture as gdn_capture

    source = Path(hybrid.__file__).read_bytes()
    module, _ = extracted_factory(source)
    namespace = dict(vars(hybrid))
    exec(compile(module, str(Path(__file__))+'::<pinned-layer-body>', 'exec'), namespace)
    make_body = namespace['_factory']
    if ids.ndim != 1 or ids.shape != labels.shape or not ids.size:
        raise ValueError('Expected matching nonempty flat token/label arrays')
    if ids.size>4096 and (getattr(model,'retained_mixers','') or
                          getattr(model,'retained_recurrent_layers',())):
        raise ValueError('Retained mixer memory policy supports at most 4096 tokens')
    if any(p.dtype != mx.float32 for p in params.values()):
        raise ValueError('Canonical FP32 master parameters required')
    block = model.c.get('block_attn_res_block_size') or max(
        1, len(model.c['hybrid_override_pattern'])//model.c['block_attn_res_n_blocks'])
    records, final_sources = boundary_plan(model.pattern, block)
    values, aux, targets = {0: params['embed.weight'][ids]}, [], []
    gradients, adjoints = {}, {}
    expert_caches = {}
    bar_caches = {}
    gdn_caches = {}
    retained_mixers = {}
    retained_bar_inputs = {}
    expert_dgrad_statistics = {}
    retain_experts = getattr(model, 'save_expert_activations', False)
    if retain_experts and not getattr(model, 'expert_buckets', False):
        raise ValueError('Saved expert activations require bucket dispatch')

    def evaluate(*arrays):
        guard()
        mx.async_eval(*arrays)
        guard()

    def notify(phase, layer=None):
        if trace is not None:
            entry = dict(phase=phase, layer=layer, mlx_active=mx.get_active_memory(),
                         mlx_peak=mx.get_peak_memory(), boundary_arrays=len(values))
            if phase == 'forward' and layer in expert_caches:
                plan = expert_caches[layer].plan
                entry['expert_plan'] = dict(
                    assignments=plan.tokens*plan.topk, padded_rows=int(plan.rows.size),
                    singleton_rows=sum(b.rows for b in plan.buckets if len(b.expert_ids)==1),
                    buckets=len(plan.buckets), active_experts=plan.active_experts)
            if phase == 'body_backward' and layer in expert_dgrad_statistics:
                entry['expert_dgrad'] = expert_dgrad_statistics[layer]
            trace(entry)

    def subset(prefix):
        return {name[len(prefix):]: value for name, value in params.items() if name.startswith(prefix)}

    def collect(prefix, keys, grads):
        for key, gradient in zip(keys, grads):
            name = prefix+key
            if name in gradients:
                raise ValueError('Unexpected shared parameter edge: '+name)
            gradients[name] = gradient

    completed_sources = set(final_sources)

    def add_adjoint(node, contribution):
        if node in completed_sources:
            # Native Stack/ExpandDims delays the final head BAR source edge
            # until later BAR fanout contributions have accumulated. Keep that
            # first/head contribution separate, streaming the rest in reverse
            # layer order. This needs only two evaluated arrays per source.
            if node not in adjoints:
                adjoints[node] = (contribution, None)
            else:
                head, running = adjoints[node]
                running = contribution if running is None else running+contribution
                evaluate(running)
                adjoints[node] = (head, running)
        else:
            adjoints[node] = contribution if node not in adjoints else adjoints[node]+contribution
            evaluate(adjoints[node])

    def take_adjoint(node):
        value = adjoints.pop(node)
        if node not in completed_sources:
            return value
        head, running = value
        if running is None:
            return head
        total = running+head
        evaluate(total)
        return total

    evaluate(values[0])
    for record in records:
        i, kind = record['layer'], record['kind']
        bar_sources = [values[n] for n in record['inputs']]
        # iter172: saved scope extended 9 -> 10 sources (layers 41-43;
        # the S-generic kernels were only ever qualified to 9, and at
        # S=10 v7's own geometry gates keep the native weighted sum
        # and the saved v4 backward fallback).
        if use_saved_bar and 2 <= len(bar_sources) <= 10:
            # capture() evaluates output+statistics under the guard,
            # replacing the evaluate(h) boundary below.
            h, bar_caches[i] = bar_capture(
                bar_sources, subset(f'block_attn_res.{i}.'),
                generation=step, guard=guard)
        else:
            h = bar_fn(bar_sources, subset(f'block_attn_res.{i}.'))
            evaluate(h)
        del bar_sources
        retained_bar_inputs[i] = h
        notify('bar_forward', i)
        body = make_body(model, step, i, kind)
        p_forward = subset(f'layers.{i}.')
        if kind == 'E' and retain_experts:
            if os.environ.get('MAC_STRUCTURAL_R3_NATIVE_EXPERTS')=='1':
                from native_experts import capture_layer as capture
            elif getattr(model, 'expert_dgrad', 'native') == 'nax-nn':
                from nax_direct_nn.saved_candidate import capture_layer as capture
            else:
                from saved_expert_layer import capture
            (delta, loss, beta), expert_caches[i] = capture(
                model.experts[i], p_forward, h, model.beta[i], model.c,
                generation=step, capacity_mode=model.expert_capacity_mode)
        elif (kind in getattr(model, 'retained_mixers', '') or
              i in getattr(model, 'retained_recurrent_layers', ())):
            from retained_layer import capture as retain_layer
            (delta, loss, beta), retained_mixers[i] = retain_layer(
                body, p_forward, h, kind, generation=step, guard=guard)
        elif kind == 'R' and use_saved_gdn:
            delta, gdn_caches[i] = gdn_capture(
                h, p_forward, model.c, generation=step, guard=guard)
            loss, beta = mx.array(0.), mx.array(0.)
        elif kind in 'W*':
            # MLX SDPA selects its training path via in_grad_tracing(). Keep
            # that context for attention forward, but discard the unused VJP
            # before evaluating outputs after the RetainGraph scope has ended.
            outputs, unused_gradients = mx.vjp(
                lambda value: list(body(p_forward, value)), [h],
                [mx.zeros_like(h), mx.array(0., mx.float32), mx.array(0., mx.float32)])
            del unused_gradients
            delta, loss, beta = outputs
            del outputs
        else:
            delta, loss, beta = body(p_forward, h)
        evaluate(delta, loss, beta)
        previous = record['partial']
        values[record['out']] = delta if previous is None else values[previous]+delta
        evaluate(values[record['out']])
        if kind == '*':
            aux.append(loss)
        if kind == 'E':
            targets.append((i, beta))
        del h, delta, loss, beta, body
        notify('forward', i)

    final_keys = tuple(subset('block_attn_res_head.'))
    final_parameters = [params['block_attn_res_head.'+k] for k in final_keys]+[params['final_norm.weight']]
    final_primals = final_parameters+[values[n] for n in final_sources]

    def final_hidden(*arrays):
        p = dict(zip(final_keys, arrays[:len(final_keys)]))
        return hybrid.norm(bar_fn(list(arrays[len(final_keys)+1:]), p), arrays[len(final_keys)])

    hidden = final_hidden(*final_primals)
    evaluate(hidden)
    head_chunk = getattr(model, 'head_chunk', 64)
    if retained_mixers:
        # Refuse the expensive head graph before allocation. This conservative
        # standard-shape reserve covers the observed ~5 GiB head workspace.
        # MLX 0.32.2's public allocator limit is a guideline, not a hard cap.
        r3=os.environ.get('MAC_STRUCTURAL_R3_FUSED_R')=='1'
        budget,reserve=(78,10) if r3 else (80,6)
        active=mx.get_active_memory()
        if ids.size > 4096 or active + reserve*2**30 > budget*2**30:
            raise RuntimeError(f'Retained forward leaves insufficient workspace: '
                               f'{active/2**30:.3f} + {reserve} GiB exceeds {budget} GiB')
    if head_chunk == 64:
        loss, dh, dhead = head_value_and_grad(hidden, labels, params['embed.weight'])
    else:
        from head_configurable import value_and_grad as configured_head
        loss, dh, dhead = configured_head(hidden, labels, params['embed.weight'], chunk_size=head_chunk)
    evaluate(loss, dh, dhead)
    # Tied head: held aside, added to the embedding scatter gradient below.
    tied_head_grad = dhead
    total_loss = loss+sum(aux)
    evaluate(total_loss)
    if not bool(mx.isfinite(total_loss)):
        raise RuntimeError('Nonfinite staged forward loss; refusing backward and optimizer update')
    outputs, local = mx.vjp(final_hidden, final_primals, [dh])
    evaluate(outputs, local)  # Deliberately OUTSIDE the mx.vjp call.
    collect('block_attn_res_head.', final_keys, local[:len(final_keys)])
    gradients['final_norm.weight'] = local[len(final_keys)]
    for node, gradient in zip(final_sources, local[len(final_keys)+1:]):
        add_adjoint(node, gradient)
    del hidden, dh, outputs, local, final_primals, final_parameters
    notify('head_backward')

    for record in reversed(records):
        i, kind = record['layer'], record['kind']
        gout = take_adjoint(record['out'])
        previous = record['partial']
        # Native Add::vjp records the direct partial edge before visiting body.
        if previous is not None:
            add_adjoint(previous, gout)
        body = make_body(model, step, i, kind)
        p = subset(f'layers.{i}.')
        keys = tuple(p)
        bar_p = subset(f'block_attn_res.{i}.')
        bar_keys = tuple(bar_p)
        bar_values = [values[n] for n in record['inputs']]
        h = retained_bar_inputs.pop(i)
        evaluate(h)

        def local_body(*arrays):
            delta, auxiliary, _ = body(dict(zip(keys, arrays[:-1])), arrays[-1])
            # The router targets/counts are stop-gradient outputs in selected
            # code; they are committed only from the original forward targets.
            return [delta, auxiliary]

        if i in retained_mixers:
            gh, layer_gradients = retained_mixers.pop(i).vjp(
                p, h, gout, generation=step, guard=guard)
            evaluate(gh, layer_gradients)
            collect(f'layers.{i}.', keys, [layer_gradients[k] for k in keys])
            del layer_gradients
        elif i in gdn_caches:
            cache = gdn_caches.pop(i)
            gh, layer_gradients = cache.vjp(
                p, h, model.c, gout, generation=step, guard=guard)
            evaluate(gh, layer_gradients)
            collect(f'layers.{i}.', keys, [layer_gradients[k] for k in keys])
            del cache, layer_gradients
        elif i in expert_caches:
            cache = expert_caches.pop(i)
            nn_stats = getattr(cache.core, 'nn_stats', None)
            gh, layer_gradients = cache.vjp(p, h, model.beta[i], model.c, gout, generation=step)
            evaluate(gh, layer_gradients)
            collect(f'layers.{i}.', keys, [layer_gradients[k] for k in keys])
            if nn_stats is not None:
                expert_dgrad_statistics[i] = dict(nn_stats)
            del nn_stats, cache, layer_gradients
        else:
            outputs, local = mx.vjp(local_body, list(p.values())+[h],
                                    [gout, mx.array(1. if kind == '*' else 0., mx.float32)])
            evaluate(outputs, local)
            collect(f'layers.{i}.', keys, local[:-1])
            gh = local[-1]
            del outputs, local
        del h, gout
        notify('body_backward', i)

        if i in bar_caches:
            # Direct v7 backward on the saved statistics; gradients are
            # evaluated inside cache.vjp under the guard.
            source_gradients, parameter_gradients = bar_caches.pop(i).vjp(
                bar_values, bar_p, gh, generation=step, guard=guard)
            collect(f'block_attn_res.{i}.', bar_keys,
                    [parameter_gradients[k] for k in bar_keys])
            for node, gradient in zip(record['inputs'], source_gradients):
                add_adjoint(node, gradient)
            del source_gradients, parameter_gradients, gh, bar_values, body, local_body
        else:
            def local_bar(*arrays):
                return bar_fn(list(arrays[len(bar_keys):]), dict(zip(bar_keys, arrays[:len(bar_keys)])))

            outputs, local = mx.vjp(local_bar, list(bar_p.values())+bar_values, [gh])
            evaluate(outputs, local)
            collect(f'block_attn_res.{i}.', bar_keys, local[:len(bar_keys)])
            for node, gradient in zip(record['inputs'], local[len(bar_keys):]):
                add_adjoint(node, gradient)
            del outputs, local, gh, bar_values, body, local_body, local_bar
        del values[record['out']]
        notify('backward', i)

    if bar_caches:
        raise ValueError('Unconsumed saved BAR caches')
    if retained_mixers:
        raise ValueError('Unconsumed retained mixer graphs')
    if gdn_caches:
        raise ValueError('Unconsumed saved GDN caches')
    if set(adjoints) != {0} or set(values) != {0}:
        raise ValueError('Unconsumed BAR boundary adjoints')
    outputs, local = mx.vjp(lambda embedding: embedding[ids], [params['embed.weight']], [take_adjoint(0)])
    evaluate(outputs, local)
    gradients['embed.weight'] = local[0] + tied_head_grad
    del tied_head_grad
    # Native value_and_grad returns the original parameter dictionary's order;
    # the selected gradient-norm left-fold depends on this ordering.
    if not set(gradients) <= set(params):
        raise ValueError('Unexpected staged gradient namespace')
    gradients = {name: gradients[name] if name in gradients else mx.zeros_like(value)
                 for name, value in params.items()}
    evaluate(gradients)
    notify('complete')
    return (total_loss, targets), gradients
