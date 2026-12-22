#!/bin/bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
set -e
cd "$(dirname "$0")"

NVC=../../src/nvc_main.x

if [ ! -x "$NVC" ]; then
    echo "Build first:"
    echo "  (cd ../../src && bash NVC_COMPILE)"
    exit 1
fi

exec "$NVC"
