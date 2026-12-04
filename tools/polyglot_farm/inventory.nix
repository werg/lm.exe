{ nixpkgs, system ? builtins.currentSystem }:
let
  pkgs = import nixpkgs { inherit system; config.allowAliases = false; };
  lib = pkgs.lib;
  sets = {
    common-lisp = pkgs.sbclPackages;
    emacs-lisp = pkgs.emacsPackages;
    haskell = pkgs.haskellPackages;
    lua = pkgs.lua54Packages;
    ocaml = pkgs.ocamlPackages;
    perl = pkgs.perlPackages;
    python = pkgs.python3Packages;
    r = pkgs.rPackages;
    vim = pkgs.vimPlugins;
  };
  list = value: if builtins.isList value then value else [ value ];
  candidate = ecosystem: set: attr:
    let
      pkg = set.${attr};
      meta = pkg.meta or { };
      licenses = list (meta.license or [ ]);
      spdx = lib.unique (builtins.map (license: license.spdxId or "") licenses);
      homepage = builtins.head (list (meta.homepage or ""));
      version = pkg.version or "";
    in
      if lib.isDerivation pkg && builtins.isString homepage
         && builtins.match "https://[^/]+/.+" homepage != null
         && builtins.isString version && version != ""
         && spdx != [ ] && !(builtins.elem "" spdx)
         && builtins.all (license: license.free or false) licenses
         && builtins.isString (meta.position or null)
         && !(meta.broken or false)
      then { inherit ecosystem attr homepage version spdx; position = meta.position; }
      else null;
  optionsFor = ecosystem: set:
    let
      attrs = builtins.attrNames set;
      next = index: left:
        if index >= builtins.length attrs || left == 0 then [ ]
        else
          let
            attr = builtins.elemAt attrs index;
            row = candidate ecosystem set attr;
            result = builtins.tryEval (builtins.deepSeq row row);
          in if result.success && result.value != null
             then [ result.value ] ++ next (index + 1) (left - 1)
             else next (index + 1) left;
    in next 0 75;
in
  lib.mapAttrs optionsFor sets
