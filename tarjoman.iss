; Tarjoman — Inno Setup 6 script
; Builds a classic installable setup.exe around the Rust release binary.
;
; Before compiling this script:
;   1. Build the exe first, so this file exists:
;        rust\target\release\tarjoman.exe   (cargo build --release, in rust\)
;   2. Keep this .iss file in the repository root (paths below are relative to it).
;
; Compile: open this file in the Inno Setup Compiler and press F9,
; or from a terminal:
;   "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" tarjoman.iss
;
; Output: installer-output\tarjoman-<version>-setup.exe
;
; AppId note: the AppId below is the *pre-Rust* one, kept on purpose so
; existing installs upgrade in place instead of installing beside the old
; app (plan §5, M5). Changing it starts a new install lineage.

#define MyAppName "Tarjoman"
#define MyAppVersion "3.7.0"
#define MyAppPublisher "Mohammad Hasan Kaman"
#define MyAppURL "https://github.com/Mohammad-Hasan-Kaman/kaman-ai-translator"
#define MyAppExeName "tarjoman.exe"

[Setup]
; AppId uniquely identifies this application. Do not change it in later
; versions, or existing installs will not upgrade in place.
AppId={{5B4612D3-5BFF-49C7-BB23-43BC61FF99B5}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=LICENSE
OutputDir=installer-output
OutputBaseFilename=tarjoman-{#MyAppVersion}-setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; Install per-user without admin rights by default; the user may switch
; to a per-machine (Program Files) install from the first wizard page.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
; The packaged app is a native Rust build; the tunnel's Windows-only
; floor no longer applies, but 10.0 is still what is tested against.
MinVersion=10.0

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "rust\target\release\tarjoman.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent