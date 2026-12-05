#!/bin/sh
# Loads the OpenAI key from the mounted secret file into this process only, then runs the command.
# The key never enters the image, a build argument, the command line or `docker inspect`.
set -eu
if [ -f /run/secrets/openai_api_key ]; then
    OPENAI_API_KEY="$(cat /run/secrets/openai_api_key)"
    export OPENAI_API_KEY
fi
exec "$@"
