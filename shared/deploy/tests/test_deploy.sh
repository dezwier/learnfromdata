#!/usr/bin/env bash
# Tests for shared/deploy/deploy: usage, bump, notes, secrets, monitoring-secrets, shared and promote.
# Run: shared/deploy/tests/test_deploy.sh
set -uo pipefail

export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
HERE="$(cd "$(dirname "$0")" && pwd)"
DEPLOY="$HERE/../deploy"
fails=0
pass() { echo "ok   $1"; }
fail() { echo "FAIL $1: $2"; fails=$((fails + 1)); }

# ---- usage

out="$("$DEPLOY" 2>&1)"; code=$?
[ $code -eq 2 ] && grep -q "deploy bump" <<<"$out" && pass "usage lists bump" || fail "usage lists bump" "code $code: $out"

# ---- bump: a scratch app repo with a bare remote, development and main on GitHub

new_repo() { # $1 = pubspec version line value; prints the repo path
  local root; root="$(mktemp -d)"
  git init -q --bare "$root/remote.git"
  git init -q -b development "$root/app"
  (
    cd "$root/app"
    git config user.email t@t; git config user.name t
    mkdir app && printf 'name: x\nversion: %s\n' "$1" > app/pubspec.yaml
    git add -A && git commit -qm init
    git remote add origin "$root/remote.git" && git push -q -u origin development && git push -q origin development:main
  )
  echo "$root"
}
remote_ref() { git --git-dir="$1/remote.git" rev-parse "$2"; }
remote_tags() { git --git-dir="$1/remote.git" tag | tr '\n' ' '; }
tag_build_of() { git --git-dir="$1/remote.git" for-each-ref --format='%(contents)' "refs/tags/$2" | sed -n 's/^build: //p'; }

check_bump() { # name, start version, bump args, want tag, want build[, setup run in the app repo first]
  local name="$1" start="$2" args="$3" tag="$4" build="$5" setup="${6:-true}" r main dev
  r="$(new_repo "$start")"
  (cd "$r/app" && eval "$setup") >/dev/null 2>&1
  main="$(remote_ref "$r" main)"; dev="$(remote_ref "$r" development)"
  out="$(cd "$r/app" && "$DEPLOY" bump $args 2>&1)"; code=$?
  local want_at="$main"; [[ "$tag" == *-beta ]] && want_at="$dev"
  if [ $code -eq 0 ] && [[ " $(remote_tags "$r")" == *" $tag "* ]] && [ "$(tag_build_of "$r" "$tag")" = "$build" ] \
     && [ "$(remote_ref "$r" "$tag^{commit}")" = "$want_at" ] \
     && [ "$(remote_ref "$r" main)" = "$main" ] && [ "$(remote_ref "$r" development)" = "$dev" ]; then
    pass "$name"
  else
    fail "$name" "code $code, tags '$(remote_tags "$r")', build '$(tag_build_of "$r" "$tag")': $out"
  fi
}

check_bump "bump patch by default" "1.4.1+45" "" "v1.4.2" 46
check_bump "bump minor" "1.4.1+45" "minor" "v1.5.0" 46
check_bump "bump major" "1.4.1+45" "major" "v2.0.0" 46
check_bump "bump beta tags -beta, on development" "1.4.1+45" "beta" "v1.4.2-beta" 46 \
  "echo y > y && git add y && git commit -qm work && git push -q origin development"
check_bump "bump minor beta" "1.4.1+45" "minor beta" "v1.5.0-beta" 46
check_bump "version without build number" "1.0.0" "" "v1.0.1" 1
check_bump "bump ios only" "1.4.1+45" "ios" "v1.4.2-ios" 46
check_bump "bump android only" "1.4.1+45" "android" "v1.4.2-android" 46
check_bump "bump ios beta, any order" "1.4.1+45" "beta ios minor" "v1.5.0-ios-beta" 46
# a release takes main as it is: development ahead, a dirty or other checkout change nothing
check_bump "a release tags main, whatever development has" "1.4.1+45" "" "v1.4.2" 46 \
  "echo y > y && git add y && git commit -qm work && git push -q origin development && echo x > stray.txt"
# the version and build go on from the tags, not pubspec.yaml (which no release changes)
check_bump "next version and build from the tags" "1.4.1+45" "" "v1.5.2" 61 \
  "git tag -a v1.5.0 -m r -m 'build: 60' && git tag -a v1.5.1-beta -m r -m 'build: 59' && git push -q origin --tags && git tag -d v1.5.1-beta"
check_bump "an older tag's build from its pubspec.yaml" "1.4.1+45" "" "v1.4.3" 51 \
  "sed -i.b 's/^version:.*/version: 1.4.2+50/' app/pubspec.yaml && git commit -qam r && git tag v1.4.2 && git push -q origin --tags && git checkout -q -b old HEAD~1"

refuses_args() { # name, bump args[, setup]
  local r; r="$(new_repo "1.4.1+45")"
  (cd "$r/app" && eval "${3:-true}") >/dev/null 2>&1
  local before; before="$(remote_tags "$r")"
  out="$(cd "$r/app" && "$DEPLOY" bump $2 2>&1)"; code=$?
  [ $code -ne 0 ] && [ "$(remote_tags "$r")" = "$before" ] && pass "$1" || fail "$1" "code $code: $out"
}
refuses_args "refuses ios and android together" "ios android"
refuses_args "refuses an unknown word" "everything"

# tag-facts: what the release workflow reads
r="$(new_repo "1.4.1+45")"
(cd "$r/app" && "$DEPLOY" bump android >/dev/null 2>&1)
out="$(cd "$r/app" && "$DEPLOY" tag-facts v1.4.2-android 2>&1)"; code=$?
[ $code -eq 0 ] && [ "$out" = "$(printf 'version=1.4.2\nbuild=46')" ] && pass "tag-facts gives the tag's version and build" || fail "tag-facts gives the tag's version and build" "code $code: $out"

# phone-version: a phone build says the newest release it holds, not pubspec.yaml's floor
r="$(new_repo "1.4.1+45")"
out="$(cd "$r/app/app" && "$DEPLOY" phone-version 2>&1)"
[ "$out" = "1.4.1+45" ] && pass "phone-version without a release is pubspec.yaml's" || fail "phone-version without a release is pubspec.yaml's" "$out"
(cd "$r/app" && "$DEPLOY" bump minor >/dev/null 2>&1 && git fetch -q origin main '+refs/tags/*:refs/tags/*' && git merge -q --ff-only origin/main)
out="$(cd "$r/app/app" && "$DEPLOY" phone-version 2>&1)"
[ "$out" = "1.5.0+46" ] && pass "phone-version is the newest release in the checkout" || fail "phone-version is the newest release in the checkout" "$out"
(cd "$r/app/app" && sed -i.b 's/^version:.*/version: 2.0.0+1/' pubspec.yaml && rm -f pubspec.yaml.b)
out="$(cd "$r/app/app" && "$DEPLOY" phone-version 2>&1)"
[ "$out" = "2.0.0+1" ] && pass "phone-version keeps a higher pubspec.yaml" || fail "phone-version keeps a higher pubspec.yaml" "$out"

# ---- notes

notes_case() { # name, setup, want
  local name="$1" setup="$2" want="$3" r
  r="$(new_repo "1.4.1+45")"
  (cd "$r/app" && eval "$setup") >/dev/null 2>&1
  out="$(cd "$r/app" && "$DEPLOY" notes HEAD 2>&1)"; code=$?
  [ $code -eq 0 ] && [ "$out" = "$want" ] && pass "$name" || fail "$name" "code $code: '$out'"
}

DEFAULT="Bug fixes and improvements."
notes_case "notes without a file" "true" "$DEFAULT"
notes_case "notes from a file, first release" "mkdir store && echo 'New quiz mode.' > store/release_notes.txt && git add -A && git commit -qm n" "New quiz mode."
notes_case "notes changed since previous tag" "mkdir store && echo old > store/release_notes.txt && git add -A && git commit -qm a && git tag v1.4.1 && echo 'Faster sync.' > store/release_notes.txt && git commit -qam b" "Faster sync."
notes_case "notes unchanged since previous tag" "mkdir store && echo old > store/release_notes.txt && git add -A && git commit -qm a && git tag v1.4.1 && echo z > z && git add z && git commit -qm c" "$DEFAULT"
notes_case "notes first tried in a beta still count" "mkdir store && echo old > store/release_notes.txt && git add -A && git commit -qm a && git tag v1.4.1 && echo 'Faster sync.' > store/release_notes.txt && git commit -qam b && git tag v1.4.2-beta && echo z > z && git add z && git commit -qm c" "Faster sync."
notes_case "notes: a one-store release counts as public" "mkdir store && echo old > store/release_notes.txt && git add -A && git commit -qm a && git tag v1.4.1-ios && echo z > z && git add z && git commit -qm c" "$DEFAULT"
notes_case "notes: a one-store beta doesn't" "mkdir store && echo old > store/release_notes.txt && git add -A && git commit -qm a && git tag v1.4.1 && echo 'Faster sync.' > store/release_notes.txt && git commit -qam b && git tag v1.4.2-ios-beta && echo z > z && git add z && git commit -qm c" "Faster sync."
notes_case "notes from an empty file" "mkdir store && : > store/release_notes.txt && git add -A && git commit -qm e" "$DEFAULT"

# ---- secrets (dry run: lists what it would set, never prints a value)

r="$(new_repo "1.4.1+45")"; keys="$r/keys"; mkdir -p "$keys" "$r/app/app/android/app"
printf 'ASC_KEY_ID=K1\nASC_ISSUER_ID=I1\n' > "$keys/asc.env"
echo p8secret > "$keys/AuthKey_K1.p8"
printf 'storeFile=../upload.jks\nstorePassword=sp\nkeyAlias=upload\nkeyPassword=kp\n' > "$r/app/app/android/key.properties"
echo jks > "$r/app/app/android/upload.jks"
echo '{"K":"definesecret"}' > "$r/app/app/.dart_defines.json"
out="$(cd "$r/app" && DEPLOY_KEYS="$keys" DEPLOY_REPO=me/app "$DEPLOY" secrets --dry-run 2>&1)"; code=$?
want="would set on me/app: ASC_KEY_ID ASC_ISSUER_ID ASC_KEY_P8 MATCH_PASSWORD ANDROID_KEYSTORE_BASE64 ANDROID_KEY_ALIAS ANDROID_KEY_PASSWORD ANDROID_STORE_PASSWORD DART_DEFINES"
[ $code -eq 0 ] && grep -qF "$want" <<<"$out" && grep -qF "not set: MATCH_GIT_TOKEN PLAY_SERVICE_ACCOUNT_JSON" <<<"$out" \
  && pass "secrets lists what it sets and skips" || fail "secrets lists what it sets and skips" "code $code: $out"
grep -q "secret\|sp$\|kp$" <<<"$out" && fail "secrets prints no values" "$out" || pass "secrets prints no values"
out="$(DEPLOY_KEYS="$keys" "$DEPLOY" monitoring-secrets --dry-run 2>&1)"; code=$?
[ $code -eq 0 ] && grep -qF "would set on private-platform: ASC_KEY_ID ASC_ISSUER_ID ASC_KEY_P8" <<<"$out" \
  && grep -qF "not set: PLAY_SERVICE_ACCOUNT_JSON" <<<"$out" && ! grep -q "secret" <<<"$out" \
  && pass "monitoring-secrets lists the store keys, no values" || fail "monitoring-secrets lists the store keys, no values" "code $code: $out"
pw1="$(grep MATCH_PASSWORD "$keys/match.env")"
(cd "$r/app" && DEPLOY_KEYS="$keys" DEPLOY_REPO=me/app "$DEPLOY" secrets --dry-run >/dev/null 2>&1)
[ -n "$pw1" ] && [ "$(grep MATCH_PASSWORD "$keys/match.env")" = "$pw1" ] && pass "secrets keeps the match password" || fail "secrets keeps the match password" "changed"

# ---- shared: every learnfromdata package at one commit

r="$(new_repo "1.0.0+1")"; L=https://github.com/dezwier/learnfromdata
sha=0123456789abcdef0123456789abcdef01234567
mkdir -p "$r/app/api" "$r/bin"
cat > "$r/app/api/requirements.txt" <<EOF
fastapi
lfd-api @ $L/archive/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.tar.gz#subdirectory=shared/api/python
lfd-jobs[sql] @ $L/archive/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.tar.gz#subdirectory=shared/jobs/python
EOF
cat > "$r/app/app/pubspec.yaml" <<EOF
name: x
version: 1.0.0+1
dependencies:
  lfd_api:
    git:
      url: $L.git
      path: shared/api/flutter
  lfd_account:
    git:
      url: $L.git
      path: shared/account/flutter
      ref: cccccccccccccccccccccccccccccccccccccccc
  # someone else's
  other:
    git:
      url: https://github.com/someone/other.git
      path: pkg
EOF
printf '#!/bin/sh\necho "$PWD $*" >> "%s/flutter.log"\n' "$r" > "$r/bin/flutter"; chmod +x "$r/bin/flutter"
(cd "$r/app" && git add -A && git commit -qm pins)
out="$(cd "$r/app" && "$DEPLOY" shared status 2>&1)"; code=$?
[ $code -ne 0 ] && grep -q "aaaaaaa  lfd-api" <<<"$out" && grep -q "no ref  lfd_api" <<<"$out" \
  && pass "shared status lists the commits and fails on more than one" || fail "shared status lists the commits and fails on more than one" "code $code: $out"
out="$(cd "$r/app/api" && PATH="$r/bin:$PATH" "$DEPLOY" shared "$sha" 2>&1)"; code=$?
p="$r/app/app/pubspec.yaml"
[ $code -eq 0 ] && [ "$(grep -c "archive/$sha.tar.gz" "$r/app/api/requirements.txt")" = 2 ] \
  && [ "$(grep -c "ref: $sha" "$p")" = 2 ] && ! grep -q cccc "$p" && ! grep -A3 'other:' "$p" | grep -q ref \
  && grep -q "/app/app pub get" "$r/flutter.log" \
  && pass "shared pins Python and Flutter, leaves other git deps" || fail "shared pins Python and Flutter, leaves other git deps" "code $code: $out $(cat "$p")"
out="$(cd "$r/app" && "$DEPLOY" shared status 2>&1)"; code=$?
[ $code -eq 0 ] && [ "$(wc -l <<<"$out" | tr -d ' ')" = 1 ] && pass "shared status after: one commit" || fail "shared status after: one commit" "code $code: $out"
sha2=fedcba9876543210fedcba9876543210fedcba98; rm -f "$r/flutter.log"
out="$(cd "$r/app" && PATH="$r/bin:$PATH" NO_PUB_GET=1 "$DEPLOY" shared "$sha2" 2>&1)"; code=$?
[ $code -eq 0 ] && [ "$(grep -c "ref: $sha2" "$p")" = 2 ] && [ ! -f "$r/flutter.log" ] \
  && pass "shared with NO_PUB_GET=1 pins without pub get (CI)" || fail "shared with NO_PUB_GET=1 pins without pub get (CI)" "code $code: $out"
out="$(cd "$r/app" && "$DEPLOY" shared abc123 2>&1)"; code=$?
[ $code -ne 0 ] && grep -q "40-character" <<<"$out" && pass "shared refuses a short commit" || fail "shared refuses a short commit" "code $code: $out"

# ---- promote: main follows development; .railway/railway.ts is planned first and applied after.
# Stand-ins: gh says CI passed, npm does nothing, railway logs its call and plans what RAILWAY_PLAN
# says (ok: matches, change, destructive, fail).

promote_repo() { # $1 = with a Railway file (1) or not; prints the repo path
  local r; r="$(new_repo 1.0.0)"; mkdir -p "$r/bin"
  printf '#!/bin/sh\necho "completed success Backend"\n' > "$r/bin/gh"
  printf '#!/bin/sh\nexit 0\n' > "$r/bin/npm"
  cat > "$r/bin/railway" <<EOF
#!/bin/sh
echo "\$*" >> "$r/railway.log"
case "\$2" in
  apply) echo applied; exit 0 ;;
  plan) case "\${RAILWAY_PLAN:-ok}" in
          ok) echo "up to date"; exit 0 ;;
          change) printf 'Plan: 0 to add, 1 to change, 0 to destroy\n  ~ Update api\n\n'; exit 2 ;;
          destructive) printf 'Plan: 0 to add, 0 to change, 1 to destroy\n! 1 destructive change(s)\n'; exit 2 ;;
          *) echo "boom"; exit 1 ;;
        esac ;;
esac
EOF
  chmod +x "$r/bin/"*
  (
    cd "$r/app"
    if [ "$1" = 1 ]; then
      mkdir .railway && printf 'return project("x", {\n  id: "11111111-2222-3333-4444-555555555555",\n});\n' > .railway/railway.ts
      echo '{}' > .railway/package.json
    fi
    echo change > change.txt && git add -A && git commit -qm change && git push -q origin development
  )
  echo "$r"
}
check_promote() { # name, with file, RAILWAY_PLAN, want main moved (1/0), want apply (1/0), want text
  local r out code moved applied
  r="$(promote_repo "$2")"
  out="$(cd "$r/app" && PATH="$r/bin:$PATH" RAILWAY_PLAN="$3" "$DEPLOY" promote 2>&1)"; code=$?
  [ "$(remote_ref "$r" main)" = "$(remote_ref "$r" development)" ] && moved=1 || moved=0
  grep -q "^config apply --project 11111111-2222-3333-4444-555555555555 --environment production" "$r/railway.log" 2>/dev/null \
    && applied=1 || applied=0
  if [ "$moved" = "$4" ] && [ "$applied" = "$5" ] && grep -q "$6" <<<"$out" && { [ "$4" = 0 ] || [ $code -eq 0 ]; }; then
    pass "$1"
  else
    fail "$1" "code $code moved $moved applied $applied: $out $(cat "$r/railway.log" 2>/dev/null)"
  fi
}
check_promote "promote without a Railway file moves main" 0 ok 1 0 "Railway deploys it"
check_promote "promote with production matching the file applies nothing" 1 ok 1 0 "production matches"
check_promote "promote applies the Railway file after moving main" 1 change 1 1 "applying .railway/railway.ts"
check_promote "promote stops on a Railway plan that deletes something" 1 destructive 0 0 "deletes something"
check_promote "promote stops on a Railway plan that fails" 1 fail 0 0 "railway config plan failed"

echo
[ $fails -eq 0 ] && echo "all passed" || { echo "$fails failed"; exit 1; }
