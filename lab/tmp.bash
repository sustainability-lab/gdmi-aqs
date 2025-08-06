git ls-files --others --exclude-standard -z | while IFS= read -r -d '' file; do
  if [ -f "$file" ] && [ $(stat -c%s "$file") -gt $((10 * 1024 * 1024)) ]; then
    echo "$file ($(du -h "$file" | cut -f1))"
  fi
done
