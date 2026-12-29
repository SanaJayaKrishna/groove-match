#!/bin/sh
# Stop the Groove Match stage Kit process (only that one: its command line names groove.kit).
C=${ISAAC_CONTAINER:-isaac-sim}
docker exec "$C" sh -c 'for p in $(pgrep -f "kit/kit /isaac-sim/extsUser/groove.stage/apps/groove.kit"); do [ "$p" != "$$" ] && kill "$p" && echo "stopped $p"; done; true'
