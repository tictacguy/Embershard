# Releasing Embershard

Releases are built and signed on the maintainer's Mac. Two keys live in that
Mac's login keychain and nowhere else on it:

| key | used for | if it is lost |
|---|---|---|
| Sparkle EdDSA private key | signing every update so installed copies accept it | Installed copies refuse every future update. Users have to download a new version by hand once. There is no recovery without an Apple Developer ID. |
| Code-signing certificate (self-signed) | giving every release the same signing identity, so macOS keeps privacy permissions across updates | A new certificate works, but macOS asks every user once more for permissions such as Files and Folders. Updates keep working. |

Both must be backed up outside the Mac (section 2).

## 1. One-time setup

### 1.1 Code-signing certificate

1. Open **Keychain Access**, then **Keychain Access > Certificate Assistant >
   Create a Certificate…**
2. Name: `Embershard Release`. Identity Type: **Self Signed Root**.
   Certificate Type: **Code Signing**. Tick **Let me override defaults**.
3. Validity period: `7300` days (20 years), so the identity does not change
   during the life of the project. Accept the other defaults; keychain:
   **login**.
4. Find the certificate in the login keychain, open it, expand **Trust** and set
   **Code Signing** to **Always Trust**. macOS asks for your password.
5. Check that it is usable:

   ```sh
   security find-identity -v -p codesigning
   ```

   The list must contain `"Embershard Release"`.

### 1.2 Sparkle EdDSA keys

```sh
cd app && swift package resolve
./.build/artifacts/sparkle/Sparkle/bin/generate_keys
```

This creates the private key in the login keychain (once; running it again only
prints the public key) and prints the public key. The public key goes into
`app/Sources/EmberShardApp/Resources/Info.plist` as `SUPublicEDKey`. It is not
secret.

## 2. Backups (do this before the first release)

Keep both private keys in an encrypted place that is not this Mac: an encrypted
disk image on a USB drive kept somewhere safe, and ideally a second copy in a
password manager. Never write a private key to an unencrypted disk.

1. Plug in the USB drive and create an encrypted disk image on it (you choose
   the password; store it in your password manager):

   ```sh
   hdiutil create -size 20m -fs APFS -encryption AES-256 \
       -volname EmbershardKeys /Volumes/<USB>/EmbershardKeys.dmg
   hdiutil attach /Volumes/<USB>/EmbershardKeys.dmg
   ```

2. Certificate: in Keychain Access, select `Embershard Release` (with its
   private key), **File > Export Items…**, format **Personal Information
   Exchange (.p12)**, save it into `/Volumes/EmbershardKeys`, and give the .p12
   its own strong password when asked.

3. Sparkle key, written straight into the encrypted volume:

   ```sh
   ./.build/artifacts/sparkle/Sparkle/bin/generate_keys -x /Volumes/EmbershardKeys/sparkle-eddsa-private-key
   ```

4. Eject: `hdiutil detach /Volumes/EmbershardKeys`, then eject the USB drive.

To restore on a new Mac: attach the image, import the .p12 by double-clicking
it (then repeat step 1.1.4 for trust), and import the Sparkle key with
`generate_keys -f /Volumes/EmbershardKeys/sparkle-eddsa-private-key`.

## 3. Each release

1. Merge staging into main through a pull request.
2. On main, run `./utils/release.sh` (maintainer only). It bumps the version,
   builds the .dmg with `SIGN_IDENTITY="Embershard Release"`, signs it for
   Sparkle with `sign_update`, publishes the GitHub Release with a single .dmg
   asset, and adds the release to the appcast with `scripts/appcast.py`.
3. Publish the updated appcast on the `gh-pages` branch.

Keep exactly one .dmg per release: copies still on v0.1.10 look for the first
.dmg of the latest GitHub release.

## 4. Rolling back

Sparkle never installs an older version over a newer one. If a release is bad:

1. Remove it from `releases.json` and regenerate the appcast, so nobody else
   receives it.
2. Publish a fixed version with a higher version number as soon as possible.
3. Users who need the previous version now can download its .dmg from the
   Releases page and replace the app by hand; their chats and settings are kept.
