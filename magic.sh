#!/bin/bash

set -e

FILE="$1"

if [ -z "$FILE" ]; then
    echo "Usage: $0 path/to/file"
    exit 1
fi

# Remove file from last commit
git reset HEAD^
git restore --staged "$FILE"
git restore "$FILE"

# Append extension to .gitattributes if not already present
EXT="*.${FILE##*.}"
LINE="${EXT} filter=lfs diff=lfs merge=lfs -text"
if ! grep -Fxq "$LINE" .gitattributes; then
    echo "$LINE" >> .gitattributes
    git add .gitattributes
fi

# Re-add the file (LFS will pick up via .gitattributes)
git add "$FILE"
git commit -m "Re-commit $FILE as LFS"
