#!/bin/bash
# Control: rescore the OLD video room (MapAnything poses, run/atrium_phone/splat) on the
# same settings as the new pose rooms: full 1920x1440, --settle, Metal. Serialised on this
# Mac's GPU by the scratchpad metal_render.lock directory.
set -u
LOCK=/private/tmp/claude-501/-Users-abyyworld-Desktop-llms-working-here-litereality/3dba2112-c4f5-423b-8511-99fb562955c0/scratchpad/metal_render.lock
until mkdir "$LOCK" 2>/dev/null; do echo "$(date +%T) lock held, waiting"; sleep 30; done
trap 'rmdir "$LOCK"' EXIT
echo "$(date +%T) lock acquired"
cd ~/LiteReality
uv run --frozen --with playwright --with lpips==0.1.4 python results/stray_quality/score.py \
    eval video_mapanything_old run/atrium_phone/splat --full --settle --gl metal \
    --results results/poses/rooms
rc=$?
echo "$(date +%T) score exit $rc"
exit $rc
