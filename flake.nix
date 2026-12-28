{
  description = "icexiv-craft: Unified FFXIV crafting simulator, RL inference/training, and read-only desktop assistant";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    crane.url = "github:ipetkov/crane";
    notist = {
      url = "github:AzurIce/notist";
      inputs = {
        nixpkgs.follows = "nixpkgs";
        flake-utils.follows = "flake-utils";
        crane.follows = "crane";
        rust-overlay.follows = "rust-overlay";
      };
    };
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      crane,
      notist,
      rust-overlay,
      flake-utils,
      ...
    }:
    flake-utils.lib.eachSystem
      [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ]
      (
        system:
        let
          overlays = [ (import rust-overlay) ];
          pkgs = import nixpkgs { inherit system overlays; };
          inherit (pkgs) lib;
          rustToolchain =
            p:
            p.rust-bin.stable."1.100.1".default.override {
              extensions = [
                "rust-src"
                "rustfmt"
                "clippy"
              ];
            };
          craneLib = (crane.mkLib pkgs).overrideToolchain rustToolchain;

          # Runtime & build libraries for eframe/egui (glow/wgpu + winit + fontdb) on Linux.
          runtimeLibs = lib.optionals pkgs.stdenv.hostPlatform.isLinux (
            with pkgs;
            [
              wayland
              libxkbcommon
              libx11
              libxcursor
              libxi
              libxrandr
              libxcb
              libGL
              vulkan-loader
              fontconfig
            ]
          );

          version = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.package.version;
          revision = self.rev or (self.dirtyRev or "unknown");

          commonArgs = {
            src = lib.cleanSourceWith {
              src = ./.;
              filter =
                path: type:
                (craneLib.filterCargoSources path type)
                || lib.hasSuffix ".gz" path
                || builtins.elem (baseNameOf path) [
                  "icexiv-craft-helper.png"
                  "icexiv-craft-helper.ico"
                  "icexiv-craft-helper.svg"
                  "icexiv-craft-helper.desktop"
                  "resources.rc"
                ];
            };
            pname = "icexiv-craft-helper";
            inherit version;
            strictDeps = true;
            nativeBuildInputs = [ pkgs.pkg-config ];
            buildInputs =
              lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.fontconfig ]
              ++ lib.optionals pkgs.stdenv.hostPlatform.isDarwin [ pkgs.apple-sdk ];
            cargoExtraArgs = "-p icexiv-craft-helper --features nix-package";
            CARGO_BUILD_JOBS = "2";
          };

          cargoArtifacts = craneLib.buildDepsOnly commonArgs;

          icexivCraftHelper = craneLib.buildPackage (
            commonArgs
            // {
              inherit cargoArtifacts;
              doCheck = false;
              ICEXIV_BUILD_COMMIT = if self ? rev then self.rev else "";
              ICEXIV_CRAFT_HELPER_BUILD_DISTRIBUTION = "nix";
              ICEXIV_CRAFT_HELPER_BUILD_VERSION = "${version}-nix.${builtins.substring 0 12 revision}";
              ICEXIV_CRAFT_HELPER_BUILD_COMMIT = if self ? rev then self.rev else "";
              ICEXIV_CRAFT_HELPER_BUILD_CHANNEL = "dev";
              nativeBuildInputs = commonArgs.nativeBuildInputs ++ [ pkgs.makeWrapper ];
              postInstall = lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
                wrapProgram "$out/bin/icexiv-craft-helper" \
                  --prefix LD_LIBRARY_PATH : "${lib.makeLibraryPath runtimeLibs}:/run/opengl-driver/lib"
                install -Dm644 ${./apps/icexiv-craft-helper/assets/icexiv-craft-helper.desktop} \
                  "$out/share/applications/icexiv-craft-helper.desktop"
                install -Dm644 ${./apps/icexiv-craft-helper/assets/icexiv-craft-helper.png} \
                  "$out/share/icons/hicolor/256x256/apps/icexiv-craft-helper.png"
                install -Dm644 ${./apps/icexiv-craft-helper/assets/icexiv-craft-helper.svg} \
                  "$out/share/icons/hicolor/scalable/apps/icexiv-craft-helper.svg"
              '';
              meta = {
                description = "Cross-platform FFXIV read-only crafting assistant (egui shell)";
                homepage = "https://icexiv.top";
                mainProgram = "icexiv-craft-helper";
                platforms = lib.platforms.linux ++ lib.platforms.darwin;
              };
            }
          );

          icexivCraftRl = craneLib.buildPackage {
            src = commonArgs.src;
            pname = "icexiv-craft-rl";
            inherit version;
            strictDeps = true;
            cargoExtraArgs = "-p icexiv-craft-rl";
            doCheck = false;
            CARGO_BUILD_JOBS = "2";
            meta = {
              description = "CPU RL training, evaluation, and model manifest CLI for FFXIV crafting";
              homepage = "https://icexiv.top";
              mainProgram = "icexiv-craft-rl";
              platforms = lib.platforms.linux ++ lib.platforms.darwin;
            };
          };
        in
        {
          packages.notist = notist.packages.${system}.default;
          packages.icexiv-craft-helper = icexivCraftHelper;
          packages.icexiv-craft-rl = icexivCraftRl;
          packages.default = icexivCraftHelper;
          apps.default = {
            type = "app";
            program = "${icexivCraftHelper}/bin/icexiv-craft-helper";
            meta = icexivCraftHelper.meta;
          };
          apps.icexiv-craft-rl = {
            type = "app";
            program = "${icexivCraftRl}/bin/icexiv-craft-rl";
            meta = icexivCraftRl.meta;
          };
          devShells.default = craneLib.devShell {
            buildInputs = runtimeLibs ++ lib.optionals pkgs.stdenv.hostPlatform.isDarwin [ pkgs.apple-sdk ];

            packages =
              (with pkgs; [
                cargo-edit
                just
                samply
                pkg-config
                python3
                nixfmt
              ])
              ++ [ notist.packages.${system}.default ];

            shellHook = lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
              export LD_LIBRARY_PATH="${lib.makeLibraryPath runtimeLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              case ":$LD_LIBRARY_PATH:" in
                *:/run/opengl-driver/lib:*) ;;
                *) export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/run/opengl-driver/lib" ;;
              esac
            '';
          };
        }
      );
}
