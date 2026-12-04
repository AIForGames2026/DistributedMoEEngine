#!/usr/bin/env bash
# Calls the desktop dashboard's API (Git Bash). Usage:
#   api.sh share SOURCE      shares OLMoE Q8_0 with gx10-02 (rank 1) and wsl (rank 2), then waits
#   api.sh verify            runs the relay again (with a second fetch on a mismatch), then waits
#   api.sh load              loads it on the three ranks (CPU on every rank, since the WSL2 build has no CUDA; f32 payloads)
#   api.sh stop
T=$(cat "$LOCALAPPDATA/Temp/dash55/dashboard.token")
U=http://127.0.0.1:8099
post() { curl -s -H "Authorization: Bearer $T" -H "Content-Type: application/json" -d "$2" $U$1; echo; }
wait_share() {
    while curl -s -H "Authorization: Bearer $T" $U/api/state | python -c "import json,sys; s=json.load(sys.stdin)['share']; print(s and s['message']); sys.exit(0 if s and s['busy'] else 3)"; do sleep 15; done
}
case $1 in
share) post /api/shares "{\"repo\":\"allenai/OLMoE-1B-7B-0924-Instruct-GGUF\",\"file\":\"olmoe-1b-7b-0924-instruct-q8_0.gguf\",\"source\":\"$2\",\"nodes\":[\"gx10-02\",\"wsl\"]}"; wait_share ;;
verify) post /api/shares/verify "{}"; wait_share ;;
load) post /api/load '{"model":"olmoe-1b-7b-0924-instruct-q8_0.gguf","nodes":["gx10-02","wsl"],"gpu":false,"payload":"f32","reuse":false}' ;;
stop) post /api/stop "{}" ;;
esac
