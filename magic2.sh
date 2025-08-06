FILE="raw_data/shapefiles/DISTRICT_BOUNDARY.dbf"

# Rewrite history to remove the file from all commits
git filter-repo --path "$FILE" --invert-paths

# Append correct LFS line
EXT="*.${FILE##*.}"
LINE="${EXT} filter=lfs diff=lfs merge=lfs -text"
grep -Fxq "$LINE" .gitattributes || echo "$LINE" >> .gitattributes

# Re-add the file (LFS picks it up via .gitattributes)
git add .gitattributes "$FILE"
git commit -m "Add $FILE with LFS"

# Push with force since history was rewritten
git push --force
