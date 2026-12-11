#!/usr/bin/env bash
# Tests for shared/deploy/deploy: usage, bump, notes, secrets, monitoring-secrets and shared.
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

# ---- bump: a scratch app repo with a bare remote

new_repo() { # $1 = pubspec version line value; prints the repo path
  local root; root="$(mktemp -d)"
  git init -q --bare "$root/remote.git"
  git init -q -b main "$root/app"
  (
    cd "$root/app"
    git config user.email t@t; git config user.name t
    mkdir app && printf 'name: x\nversion: %s\n' "$1" > app/pubspec.yaml
    git add -A && git commit -qm init
    git remote add origin "$root/remote.git" && git push -q -u origin main
  )
  echo "$root"
}
version_of() { sed -n 's/^version: *//p' "$1/app/app/pubspec.yaml"; }
remote_tags() { git --git-dir="$1/remote.git" tag | tr '\n' ' '; }

check_bump() { # name, start version, bump args, want version, want tag[, want commit subject]
  local name="$1" start="$2" args="$3" want="$4" tag="$5" subject="${6:-Release ${4%%+*}}" r
  r="$(new_repo "$start")"
  out="$(cd "$r/app" && "$DEPLOY" bump $args 2>&1)"; code=$?
  local got; got="$(version_of "$r")"
  local msg; msg="$(git -C "$r/app" log -1 --format=%s)"
  if [ $code -eq 0 ] && [ "$got" = "$want" ] && [[ " $(remote_tags "$r")" == *" $tag "* ]] \
     && [ "$msg" = "$subject" ] && [ "$(git -C "$r/app" rev-parse HEAD)" = "$(git --git-dir="$r/remote.git" rev-parse main)" ]; then
    pass "$name"
  else
    fail "$name" "code $code, version $got, tags '$(remote_tags "$r")', commit '$msg': $out"
  fi
}

check_bump "bump patch by default" "1.4.1+45" "" "1.4.2+46" "v1.4.2"
check_bump "bump minor" "1.4.1+45" "minor" "1.5.0+46" "v1.5.0"
check_bump "bump major" "1.4.1+45" "major" "2.0.0+46" "v2.0.0"
check_bump "bump beta tags -beta" "1.4.1+45" "beta" "1.4.2+46" "v1.4.2-beta"
check_bump "bump minor beta" "1.4.1+45" "minor beta" "1.5.0+46" "v1.5.0-beta"
check_bump "version without build number" "1.0.0" "" "1.0.1+1" "v1.0.1"
check_bump "bump ios only" "1.4.1+45" "ios" "1.4.2+46" "v1.4.2-ios" "Release 1.4.2 (ios only)"
check_bump "bump android only" "1.4.1+45" "android" "1.4.2+46" "v1.4.2-android" "Release 1.4.2 (android only)"
check_bump "bump ios beta, any order" "1.4.1+45" "beta ios minor" "1.5.0+46" "v1.5.0-ios-beta" "Release 1.5.0 (ios only)"

refuses() { # name, setup command run in the app repo
  local name="$1" setup="$2" r
  r="$(new_repo "1.4.1+45")"
  (cd "$r/app" && eval "$setup") >/dev/null 2>&1
  local before; before="$(git -C "$r/app" rev-parse HEAD)"
  out="$(cd "$r/app" && "$DEPLOY" bump 2>&1)"; code=$?
  if [ $code -ne 0 ] && [ "$(version_of "$r")" = "1.4.1+45" ] && [ "$(git -C "$r/app" rev-parse HEAD)" = "$before" ]; then
    pass "$name"
  else
    fail "$name" "code $code, version $(version_of "$r"): $out"
  fi
}

refuses_args() { # name, bump args
  local r; r="$(new_repo "1.4.1+45")"
  out="$(cd "$r/app" && "$DEPLOY" bump $2 2>&1)"; code=$?
  [ $code -ne 0 ] && [ "$(version_of "$r")" = "1.4.1+45" ] && pass "$1" || fail "$1" "code $code: $out"
}
refuses_args "refuses ios and android together" "ios android"

refuses "refuses a dirty tree" "echo x > stray.txt && git add stray.txt"
refuses "refuses off main" "git checkout -q -b feature"
refuses "refuses an existing tag" "git tag v1.4.2 && git push -q origin v1.4.2"
refuses "refuses when behind the remote" "git clone -q -b main ../remote.git ../other && cd ../other && git config user.email t@t && git config user.name t && echo y > y && git add y && git commit -qm y && git push -q"

# ---- a public release ships what production holds

with_production() { # repo, setup run in the app repo before production is cut, after it
  (cd "$1/app" && git push -q origin main:production && eval "$2") >/dev/null 2>&1
}
remote_ref() { git --git-dir="$1/remote.git" rev-parse "$2"; }

r="$(new_repo "1.4.1+45")"; with_production "$r" ""
out="$(cd "$r/app" && "$DEPLOY" bump 2>&1)"; code=$?
[ $code -eq 0 ] && [ "$(remote_ref "$r" production)" = "$(remote_ref "$r" main)" ] && [ "$(remote_ref "$r" production)" = "$(remote_ref "$r" 'v1.4.2^{commit}')" ] \
  && pass "release moves production to the release commit" || fail "release moves production to the release commit" "code $code: $out"

r="$(new_repo "1.4.1+45")"; with_production "$r" "echo y > y && git add y && git commit -qm 'app work' && git push -q origin main"
before="$(remote_ref "$r" production)"
out="$(cd "$r/app" && "$DEPLOY" bump 2>&1)"; code=$?
[ $code -ne 0 ] && grep -q "make promote first" <<<"$out" && [ "$(version_of "$r")" = "1.4.1+45" ] && [ "$(remote_ref "$r" production)" = "$before" ] \
  && pass "release refuses while main is ahead of production" || fail "release refuses while main is ahead of production" "code $code: $out"

r="$(new_repo "1.4.1+45")"; with_production "$r" "echo y > y && git add y && git commit -qm 'app work' && git push -q origin main"
before="$(remote_ref "$r" production)"
out="$(cd "$r/app" && "$DEPLOY" bump beta 2>&1)"; code=$?
[ $code -eq 0 ] && [ "$(remote_ref "$r" production)" = "$before" ] && [[ " $(remote_tags "$r")" == *" v1.4.2-beta "* ]] \
  && pass "a beta needs no promote and leaves production" || fail "a beta needs no promote and leaves production" "code $code: $out"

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

echo
[ $fails -eq 0 ] && echo "all passed" || { echo "$fails failed"; exit 1; }
