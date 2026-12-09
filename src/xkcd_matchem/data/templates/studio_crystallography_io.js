/* Copyright 2026 xkcd-matchem contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
/**
 * Client-side 230-space-group crystallography, symmetry/orbit analysis,
 * nonorthogonal LLL MIC structure validation, and full-fidelity structure I/O.
 *
 * Exposes `globalThis.XMCrystIO` in browsers and `module.exports` in Node.js
 * with 1:1 numerical parity against Python Milestone 2.
 */
(function (root) {
  "use strict";

  const VALIDATION_DISCLAIMER =
    "Geometric validation checks interatomic distances and lattice sanity only; " +
    "it does not establish thermodynamic stability, electronic convergence, or force relaxation.";

  const BOHR_TO_ANGSTROM = 0.529177210544;
  const DEFAULT_BOND_SCALE = 1.20;
  const MAX_CLIENT_ATOMS = 100000;

  const ELEM_SYMBOLS = [
    null,
    "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar",
    "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br","Kr",
    "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te","I","Xe",
    "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn",
    "Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr",
    "Rf","Db","Sg","Bh","Hs","Mt","Ds","Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og"
  ];

  const ELEM_COV_RADII = [
    0.0,
    0.32,0.46,1.33,1.02,0.85,0.75,0.71,0.63,0.64,0.67,1.55,1.39,1.26,1.16,1.11,1.03,0.99,0.96,
    1.96,1.71,1.48,1.36,1.34,1.22,1.19,1.16,1.11,1.1,1.12,1.18,1.24,1.21,1.21,1.16,1.14,1.17,
    2.1,1.85,1.63,1.54,1.47,1.38,1.28,1.25,1.25,1.2,1.28,1.36,1.42,1.4,1.4,1.36,1.33,1.31,
    2.32,1.96,1.8,1.63,1.76,1.74,1.73,1.72,1.68,1.69,1.68,1.67,1.66,1.65,1.64,1.7,1.62,
    1.52,1.46,1.37,1.31,1.29,1.22,1.23,1.24,1.33,1.44,1.44,1.51,1.45,1.47,1.42,
    2.23,2.01,1.86,1.75,1.69,1.7,1.71,1.72,1.66,1.66,1.68,1.68,1.65,1.67,1.73,1.76,1.61,
    1.57,1.49,1.43,1.41,1.34,1.29,1.28,1.21,1.22,1.36,1.43,1.62,1.75,1.65,1.57
  ];

  const SYMBOL_TO_Z = Object.create(null);
  const SYMBOL_LOWER_TO_CANON = Object.create(null);
  for (let z = 1; z < ELEM_SYMBOLS.length; z++) {
    const sym = ELEM_SYMBOLS[z];
    SYMBOL_TO_Z[sym] = z;
    SYMBOL_LOWER_TO_CANON[sym.toLowerCase()] = sym;
  }

  /* @xm-standalone-start:const DEFAULT_SG_TABLE = null; */
  const DEFAULT_SG_TABLE = {
    specs: {
      "1":[1,"P",["x,y,z"]],"2":[2,"P",["-x,-y,-z"]],"3":[2,"P",["-x,y,-z"]],"4":[2,"P",["-x,y+1/2,-z"]],
      "5":[4,"C",["-x,y,-z"]],"6":[2,"P",["x,-y,z"]],"7":[2,"P",["x,-y,z+1/2"]],"8":[4,"C",["x,-y,z"]],
      "9":[4,"C",["x,-y,z+1/2"]],"10":[4,"P",["-x,y,-z","x,-y,z"]],"11":[4,"P",["-x,y+1/2,-z","x,-y+1/2,z"]],
      "12":[8,"C",["-x,y,-z","x,-y,z"]],"13":[4,"P",["-x,y,-z+1/2","x,-y,z+1/2"]],
      "14":[4,"P",["-x,y+1/2,-z+1/2","x,-y+1/2,z+1/2"]],"15":[8,"C",["-x,y,-z+1/2","x,-y,z+1/2"]],
      "16":[4,"P",["-x,-y,z","-x,y,-z"]],"17":[4,"P",["-x,-y,z+1/2","-x,y,-z+1/2"]],
      "18":[4,"P",["-x,-y,z","-x+1/2,y+1/2,-z"]],"19":[4,"P",["-x+1/2,-y,z+1/2","-x,y+1/2,-z+1/2"]],
      "20":[8,"C",["-x,-y,z+1/2","-x,y,-z+1/2"]],"21":[8,"C",["-x,-y,z","-x,y,-z"]],
      "22":[16,"F",["-x,-y,z","-x,y,-z"]],"23":[8,"I",["-x,-y,z","-x,y,-z"]],
      "24":[8,"I",["-x,-y+1/2,z","-x+1/2,y,-z"]],"25":[4,"P",["-x,-y,z","x,-y,z"]],
      "26":[4,"P",["-x,-y,z+1/2","x,-y,z+1/2"]],"27":[4,"P",["-x,-y,z","x,-y,z+1/2"]],
      "28":[4,"P",["-x,-y,z","x+1/2,-y,z"]],"29":[4,"P",["-x,-y,z+1/2","x+1/2,-y,z"]],
      "30":[4,"P",["-x,-y,z","x,-y+1/2,z+1/2"]],"31":[4,"P",["-x+1/2,-y,z+1/2","x+1/2,-y,z+1/2"]],
      "32":[4,"P",["-x,-y,z","x+1/2,-y+1/2,z"]],"33":[4,"P",["-x,-y,z+1/2","x+1/2,-y+1/2,z"]],
      "34":[4,"P",["-x,-y,z","x+1/2,-y+1/2,z+1/2"]],"35":[8,"C",["-x,-y,z","x,-y,z"]],
      "36":[8,"C",["-x,-y,z+1/2","x,-y,z+1/2"]],"37":[8,"C",["-x,-y,z","x,-y,z+1/2"]],
      "38":[8,"A",["-x,-y,z","x,-y,z"]],"39":[8,"A",["-x,-y,z","x,-y,z+1/2"]],
      "40":[8,"A",["-x,-y,z","x+1/2,-y,z"]],"41":[8,"A",["-x,-y,z","x+1/2,-y+1/2,z"]],
      "42":[16,"F",["-x,-y,z","x,-y,z"]],"43":[16,"F",["-x,-y,z","x+1/4,-y+1/4,z+1/4"]],
      "44":[8,"I",["-x,-y,z","x,-y,z"]],"45":[8,"I",["-x,-y,z","x,-y,z+1/2"]],
      "46":[8,"I",["-x,-y,z","x+1/2,-y,z"]],"47":[8,"P",["-x,-y,z","-x,y,-z","x,-y,z"]],
      "48":[8,"P",["-x+1/2,-y+1/2,z","-x+1/2,y,-z+1/2","x+1/2,-y,z+1/2"]],
      "49":[8,"P",["-x,-y,z","-x,y,-z+1/2","x,-y,z+1/2"]],
      "50":[8,"P",["-x+1/2,-y+1/2,z","-x+1/2,y,-z","x+1/2,-y,z"]],
      "51":[8,"P",["-x+1/2,-y,z","-x,y,-z","x,-y,z"]],
      "52":[8,"P",["-x+1/2,-y,z","-x+1/2,y+1/2,-z+1/2","x+1/2,-y+1/2,z+1/2"]],
      "53":[8,"P",["-x+1/2,-y,z+1/2","-x+1/2,y,-z+1/2","x+1/2,-y,z+1/2"]],
      "54":[8,"P",["-x+1/2,-y,z","-x,y,-z+1/2","x,-y,z+1/2"]],
      "55":[8,"P",["-x,-y,z","-x+1/2,y+1/2,-z","x+1/2,-y+1/2,z"]],
      "56":[8,"P",["-x+1/2,-y+1/2,z","-x,y+1/2,-z+1/2","x,-y+1/2,z+1/2"]],
      "57":[8,"P",["-x,-y,z+1/2","-x,y+1/2,-z+1/2","x,-y+1/2,z+1/2"]],
      "58":[8,"P",["-x,-y,z","-x+1/2,y+1/2,-z+1/2","x+1/2,-y+1/2,z+1/2"]],
      "59":[8,"P",["-x+1/2,-y+1/2,z","-x,y+1/2,-z","x,-y+1/2,z"]],
      "60":[8,"P",["-x+1/2,-y+1/2,z+1/2","-x,y,-z+1/2","x,-y,z+1/2"]],
      "61":[8,"P",["-x+1/2,-y,z+1/2","-x,y+1/2,-z+1/2","x,-y+1/2,z+1/2"]],
      "62":[8,"P",["-x+1/2,-y,z+1/2","-x,y+1/2,-z","x,-y+1/2,z"]],
      "63":[16,"C",["-x,-y,z+1/2","-x,y,-z+1/2","x,-y,z+1/2"]],
      "64":[16,"C",["-x,-y+1/2,z+1/2","-x,y+1/2,-z+1/2","x,-y+1/2,z+1/2"]],
      "65":[16,"C",["-x,-y,z","-x,y,-z","x,-y,z"]],"66":[16,"C",["-x,-y,z","-x,y,-z+1/2","x,-y,z+1/2"]],
      "67":[16,"C",["-x+1/2,-y,z","-x+1/2,y,-z","x+1/2,-y,z"]],
      "68":[16,"C",["-x+1/2,-y,z","-x,y,-z+1/2","x,-y,z+1/2"]],
      "69":[32,"F",["-x,-y,z","-x,y,-z","x,-y,z"]],
      "70":[32,"F",["-x+1/4,-y+1/4,z","-x+1/4,y,-z+1/4","x+1/4,-y,z+1/4"]],
      "71":[16,"I",["-x,-y,z","-x,y,-z","x,-y,z"]],
      "72":[16,"I",["-x,-y,z","-x,y,-z+1/2","x,-y,z+1/2"]],
      "73":[16,"I",["-x,-y+1/2,z","-x+1/2,y,-z","x+1/2,-y,z"]],
      "74":[16,"I",["-x,-y+1/2,z","-x,y+1/2,-z","x,-y+1/2,z"]],
      "75":[4,"P",["-y,x,z"]],"76":[4,"P",["-y,x,z+1/4"]],"77":[4,"P",["-y,x,z+1/2"]],
      "78":[4,"P",["-y,x,z+3/4"]],"79":[8,"I",["-y,x,z"]],"80":[8,"I",["-y,x+1/2,z+1/4"]],
      "81":[4,"P",["y,-x,-z"]],"82":[8,"I",["y,-x,-z"]],"83":[8,"P",["-y,x,z","y,-x,-z"]],
      "84":[8,"P",["-y,x,z+1/2","y,-x,-z+1/2"]],"85":[8,"P",["-y+1/2,x,z","y+1/2,-x,-z"]],
      "86":[8,"P",["-y,x+1/2,z+1/2","y,-x+1/2,-z+1/2"]],"87":[16,"I",["-y,x,z","y,-x,-z"]],
      "88":[16,"I",["-y+3/4,x+1/4,z+1/4","y+3/4,-x+1/4,-z+1/4"]],"89":[8,"P",["-y,x,z","-x,y,-z"]],
      "90":[8,"P",["-y+1/2,x+1/2,z","-x+1/2,y+1/2,-z"]],"91":[8,"P",["-y,x,z+1/4","-x,y,-z"]],
      "92":[8,"P",["-y+1/2,x+1/2,z+1/4","-x+1/2,y+1/2,-z+1/4"]],"93":[8,"P",["-y,x,z+1/2","-x,y,-z"]],
      "94":[8,"P",["-y+1/2,x+1/2,z+1/2","-x+1/2,y+1/2,-z+1/2"]],"95":[8,"P",["-y,x,z+3/4","-x,y,-z"]],
      "96":[8,"P",["-y+1/2,x+1/2,z+3/4","-x+1/2,y+1/2,-z+3/4"]],"97":[16,"I",["-y,x,z","-x,y,-z"]],
      "98":[16,"I",["-y,x+1/2,z+1/4","-x,y+1/2,-z+1/4"]],"99":[8,"P",["-y,x,z","x,-y,z"]],
      "100":[8,"P",["-y,x,z","x+1/2,-y+1/2,z"]],"101":[8,"P",["-y,x,z+1/2","x,-y,z+1/2"]],
      "102":[8,"P",["-y+1/2,x+1/2,z+1/2","x+1/2,-y+1/2,z+1/2"]],"103":[8,"P",["-y,x,z","x,-y,z+1/2"]],
      "104":[8,"P",["-y,x,z","x+1/2,-y+1/2,z+1/2"]],"105":[8,"P",["-y,x,z+1/2","x,-y,z"]],
      "106":[8,"P",["-y,x,z+1/2","x+1/2,-y+1/2,z"]],"107":[16,"I",["-y,x,z","x,-y,z"]],
      "108":[16,"I",["-y,x,z","x,-y,z+1/2"]],"109":[16,"I",["-y,x+1/2,z+1/4","x,-y,z"]],
      "110":[16,"I",["-y,x+1/2,z+1/4","x,-y,z+1/2"]],"111":[8,"P",["y,-x,-z","-x,y,-z"]],
      "112":[8,"P",["y,-x,-z","-x,y,-z+1/2"]],"113":[8,"P",["y,-x,-z","-x+1/2,y+1/2,-z"]],
      "114":[8,"P",["y,-x,-z","-x+1/2,y+1/2,-z+1/2"]],"115":[8,"P",["y,-x,-z","x,-y,z"]],
      "116":[8,"P",["y,-x,-z","x,-y,z+1/2"]],"117":[8,"P",["y,-x,-z","x+1/2,-y+1/2,z"]],
      "118":[8,"P",["y,-x,-z","x+1/2,-y+1/2,z+1/2"]],"119":[16,"I",["y,-x,-z","x,-y,z"]],
      "120":[16,"I",["y,-x,-z","x,-y,z+1/2"]],"121":[16,"I",["y,-x,-z","-x,y,-z"]],
      "122":[16,"I",["y,-x,-z","-x,y+1/2,-z+1/4"]],"123":[16,"P",["-y,x,z","y,-x,-z","-x,y,-z"]],
      "124":[16,"P",["-y,x,z","y,-x,-z","-x,y,-z+1/2"]],
      "125":[16,"P",["-y+1/2,x,z","y+1/2,-x,-z","-x+1/2,y,-z"]],
      "126":[16,"P",["-y+1/2,x,z","y+1/2,-x,-z","-x+1/2,y,-z+1/2"]],
      "127":[16,"P",["-y,x,z","y,-x,-z","-x+1/2,y+1/2,-z"]],
      "128":[16,"P",["-y,x,z","y,-x,-z","-x+1/2,y+1/2,-z+1/2"]],
      "129":[16,"P",["-y+1/2,x,z","y+1/2,-x,-z","-x,y+1/2,-z"]],
      "130":[16,"P",["-y+1/2,x,z","y+1/2,-x,-z","-x,y+1/2,-z+1/2"]],
      "131":[16,"P",["-y,x,z+1/2","y,-x,-z+1/2","-x,y,-z"]],
      "132":[16,"P",["-y,x,z+1/2","y,-x,-z+1/2","-x,y,-z+1/2"]],
      "133":[16,"P",["-y+1/2,x,z+1/2","y+1/2,-x,-z+1/2","-x+1/2,y,-z"]],
      "134":[16,"P",["-y+1/2,x,z+1/2","y+1/2,-x,-z+1/2","-x+1/2,y,-z+1/2"]],
      "135":[16,"P",["-y,x,z+1/2","y,-x,-z+1/2","-x+1/2,y+1/2,-z"]],
      "136":[16,"P",["-y+1/2,x+1/2,z+1/2","y+1/2,-x+1/2,-z+1/2","-x+1/2,y+1/2,-z+1/2"]],
      "137":[16,"P",["-y+1/2,x,z+1/2","y+1/2,-x,-z+1/2","-x,y+1/2,-z"]],
      "138":[16,"P",["-y+1/2,x,z+1/2","y+1/2,-x,-z+1/2","-x,y+1/2,-z+1/2"]],
      "139":[32,"I",["-y,x,z","y,-x,-z","-x,y,-z"]],
      "140":[32,"I",["-y,x,z","y,-x,-z","-x,y,-z+1/2"]],
      "141":[32,"I",["-y+1/4,x+3/4,z+1/4","y+1/4,-x+3/4,-z+1/4","-x,y+1/2,-z"]],
      "142":[32,"I",["-y+1/4,x+3/4,z+1/4","y+1/4,-x+3/4,-z+1/4","-x+1/2,y,-z"]],
      "143":[3,"P",["-x+y,-x,z"]],"144":[3,"P",["-x+y,-x,z+2/3"]],"145":[3,"P",["-x+y,-x,z+1/3"]],
      "146":[9,"R",["-x+y,-x,z"]],"147":[6,"P",["y,-x+y,-z"]],"148":[18,"R",["y,-x+y,-z"]],
      "149":[6,"P",["-x+y,-x,z","-y,-x,-z"]],"150":[6,"P",["-x+y,-x,z","y,x,-z"]],
      "151":[6,"P",["-x+y,-x,z+2/3","-y,-x,-z+2/3"]],"152":[6,"P",["-x+y,-x,z+2/3","y,x,-z"]],
      "153":[6,"P",["-x+y,-x,z+1/3","-y,-x,-z+1/3"]],"154":[6,"P",["-x+y,-x,z+1/3","y,x,-z"]],
      "155":[18,"R",["-x+y,-x,z","y,x,-z"]],"156":[6,"P",["-x+y,-x,z","-y,-x,z"]],
      "157":[6,"P",["-x+y,-x,z","y,x,z"]],"158":[6,"P",["-x+y,-x,z","-y,-x,z+1/2"]],
      "159":[6,"P",["-x+y,-x,z","y,x,z+1/2"]],"160":[18,"R",["-x+y,-x,z","-y,-x,z"]],
      "161":[18,"R",["-x+y,-x,z","-y,-x,z+1/2"]],"162":[12,"P",["y,-x+y,-z","-y,-x,-z"]],
      "163":[12,"P",["y,-x+y,-z","-y,-x,-z+1/2"]],"164":[12,"P",["y,-x+y,-z","y,x,-z"]],
      "165":[12,"P",["y,-x+y,-z","y,x,-z+1/2"]],"166":[36,"R",["y,-x+y,-z","y,x,-z"]],
      "167":[36,"R",["y,-x+y,-z","y,x,-z+1/2"]],"168":[6,"P",["y,-x+y,z"]],
      "169":[6,"P",["y,-x+y,z+5/6"]],"170":[6,"P",["y,-x+y,z+1/6"]],"171":[6,"P",["y,-x+y,z+2/3"]],
      "172":[6,"P",["y,-x+y,z+1/3"]],"173":[6,"P",["y,-x+y,z+1/2"]],"174":[6,"P",["-x+y,-x,-z"]],
      "175":[12,"P",["-x+y,-x,-z","-x,-y,z"]],"176":[12,"P",["-x+y,-x,-z+1/2","-x,-y,z+1/2"]],
      "177":[12,"P",["y,-x+y,z","y,x,-z"]],"178":[12,"P",["y,-x+y,z+5/6","y,x,-z+1/3"]],
      "179":[12,"P",["y,-x+y,z+1/6","y,x,-z+2/3"]],"180":[12,"P",["y,-x+y,z+2/3","y,x,-z+2/3"]],
      "181":[12,"P",["y,-x+y,z+1/3","y,x,-z+1/3"]],"182":[12,"P",["y,-x+y,z+1/2","y,x,-z"]],
      "183":[12,"P",["y,-x+y,z","y,x,z"]],"184":[12,"P",["y,-x+y,z","y,x,z+1/2"]],
      "185":[12,"P",["y,-x+y,z+1/2","y,x,z"]],"186":[12,"P",["y,-x+y,z+1/2","y,x,z+1/2"]],
      "187":[12,"P",["-x+y,-x,-z","-y,-x,-z"]],"188":[12,"P",["-x+y,-x,-z+1/2","-y,-x,-z"]],
      "189":[12,"P",["-x+y,-x,-z","y,x,-z"]],"190":[12,"P",["-x+y,-x,-z+1/2","y,x,-z"]],
      "191":[24,"P",["-x+y,-x,-z","-x,-y,z","y,x,-z"]],
      "192":[24,"P",["-x+y,-x,-z","-x,-y,z","y,x,-z+1/2"]],
      "193":[24,"P",["-x+y,-x,-z+1/2","-x,-y,z+1/2","y,x,-z+1/2"]],
      "194":[24,"P",["-x+y,-x,-z+1/2","-x,-y,z+1/2","y,x,-z"]],
      "195":[12,"P",["z,x,y","-x,-y,z"]],"196":[48,"F",["z,x,y","-x,-y,z"]],
      "197":[24,"I",["z,x,y","-x,-y,z"]],"198":[12,"P",["z,x,y","-x+1/2,-y,z+1/2"]],
      "199":[24,"I",["z,x,y","-x,-y+1/2,z"]],"200":[24,"P",["-y,-z,-x","-x,-y,z"]],
      "201":[24,"P",["-y,-z,-x","-x+1/2,-y+1/2,z"]],"202":[96,"F",["-y,-z,-x","-x,-y,z"]],
      "203":[96,"F",["-y,-z,-x","-x+1/4,-y+1/4,z"]],"204":[48,"I",["-y,-z,-x","-x,-y,z"]],
      "205":[24,"P",["-y,-z,-x","-x+1/2,-y,z+1/2"]],"206":[48,"I",["-y,-z,-x","-x,-y+1/2,z"]],
      "207":[24,"P",["-y,x,z","z,x,y"]],"208":[24,"P",["-y+1/2,x+1/2,z+1/2","z,x,y"]],
      "209":[96,"F",["-y,x,z","z,x,y"]],"210":[96,"F",["-y+1/4,x+1/4,z+1/4","z,x,y"]],
      "211":[48,"I",["-y,x,z","z,x,y"]],"212":[24,"P",["-y+3/4,x+1/4,z+3/4","z,x,y"]],
      "213":[24,"P",["-y+1/4,x+3/4,z+1/4","z,x,y"]],"214":[48,"I",["-y+1/4,x+3/4,z+1/4","z,x,y"]],
      "215":[24,"P",["y,-x,-z","z,x,y"]],"216":[96,"F",["y,-x,-z","z,x,y"]],
      "217":[48,"I",["y,-x,-z","z,x,y"]],"218":[24,"P",["y+1/2,-x+1/2,-z+1/2","z,x,y"]],
      "219":[96,"F",["y,-x,-z+1/2","z,x,y"]],"220":[48,"I",["y+1/4,-x+3/4,-z+1/4","z,x,y"]],
      "221":[48,"P",["-y,-z,-x","-y,x,z"]],"222":[48,"P",["-y,-z,-x","-y+1/2,x,z"]],
      "223":[48,"P",["-y,-z,-x","-y+1/2,x+1/2,z+1/2"]],"224":[48,"P",["-y,-z,-x","-y,x+1/2,z+1/2"]],
      "225":[192,"F",["-y,-z,-x","-y,x,z"]],"226":[192,"F",["-y,-z,-x","-y,x,z+1/2"]],
      "227":[192,"F",["-y,-z,-x","-y,x+1/4,z+1/4"]],"228":[192,"F",["-y,-z,-x","-y,x+3/4,z+1/4"]],
      "229":[96,"I",["-y,-z,-x","-y,x,z"]],"230":[96,"I",["-y,-z,-x","-y+1/4,x+3/4,z+1/4"]]
    },
    origin1: {
      "48":[8,"P",["-x,-y,z","-x,y,-z","x+1/2,-y+1/2,z+1/2"]],
      "50":[8,"P",["-x,-y,z","-x,y,-z","x+1/2,-y+1/2,z"]],
      "59":[8,"P",["-x,-y,z","-x+1/2,y+1/2,-z","x,-y,z"]],
      "68":[16,"C",["-x,-y,z","-x,y,-z","x,-y+1/2,z+1/2"]],
      "70":[32,"F",["-x,-y,z","-x,y,-z","x+1/4,-y+1/4,z+1/4"]],
      "85":[8,"P",["-y+1/2,x+1/2,z","y,-x,-z"]],
      "86":[8,"P",["-y+1/2,x+1/2,z+1/2","y,-x,-z"]],
      "88":[16,"I",["-y,x+1/2,z+1/4","y,-x,-z"]],
      "125":[16,"P",["-y,x,z","y+1/2,-x+1/2,-z","-x,y,-z"]],
      "126":[16,"P",["-y,x,z","y+1/2,-x+1/2,-z+1/2","-x,y,-z"]],
      "129":[16,"P",["-y+1/2,x+1/2,z","y,-x,-z","-x+1/2,y+1/2,-z"]],
      "130":[16,"P",["-y+1/2,x+1/2,z","y,-x,-z","-x+1/2,y+1/2,-z+1/2"]],
      "133":[16,"P",["-y+1/2,x+1/2,z+1/2","y,-x,-z","-x,y,-z+1/2"]],
      "134":[16,"P",["-y+1/2,x+1/2,z+1/2","y,-x,-z","-x,y,-z"]],
      "137":[16,"P",["-y+1/2,x+1/2,z+1/2","y,-x,-z","-x+1/2,y+1/2,-z+1/2"]],
      "138":[16,"P",["-y+1/2,x+1/2,z+1/2","y,-x,-z","-x+1/2,y+1/2,-z"]],
      "141":[32,"I",["-y,x+1/2,z+1/4","y,-x,-z","-x,y+1/2,-z+1/4"]],
      "142":[32,"I",["-y,x+1/2,z+1/4","y,-x,-z","-x+1/2,y,-z+1/4"]],
      "201":[24,"P",["-y+1/2,-z+1/2,-x+1/2","-x,-y,z"]],
      "203":[96,"F",["-y+1/4,-z+1/4,-x+1/4","-x,-y,z"]],
      "222":[48,"P",["-y+1/2,-z+1/2,-x+1/2","-y,x,z"]],
      "224":[48,"P",["-y+1/2,-z+1/2,-x+1/2","-y+1/2,x+1/2,z+1/2"]],
      "227":[192,"F",["-y+1/4,-z+1/4,-x+1/4","-y+1/4,x+1/4,z+1/4"]],
      "228":[192,"F",["-y+1/4,-z+1/4,-x+3/4","-y+1/4,x+1/4,z+1/4"]]
    },
    hm_to_it: {
      "p1":1,"p-1":2,"p121":3,"p2":3,"p1211":4,"p21":4,"a2":5,"c121":5,"c2":5,"i2":5,"p1m1":6,"pm":6,
      "p1c1":7,"pa":7,"pc":7,"pn":7,"am":8,"c1m1":8,"cm":8,"im":8,"aa":9,"c1c1":9,"cc":9,"ia":9,
      "p12/m1":10,"p2/m":10,"p121/m1":11,"p21/m":11,"a2/m":12,"c12/m1":12,"c2/m":12,"i2/m":12,
      "p12/c1":13,"p2/a":13,"p2/c":13,"p2/n":13,"p121/a1":14,"p121/c1":14,"p121/n1":14,"p21/a":14,
      "p21/c":14,"p21/n":14,"a2/a":15,"c12/c1":15,"c2/c":15,"i2/a":15,"i2/c":15,"p222":16,"p2221":17,
      "p21212":18,"p212121":19,"c2221":20,"c222":21,"f222":22,"i222":23,"i212121":24,"pmm2":25,
      "pmc21":26,"pcc2":27,"pma2":28,"pca21":29,"pnc2":30,"pmn21":31,"pba2":32,"pna21":33,"pnn2":34,
      "cmm2":35,"cmc21":36,"ccc2":37,"amm2":38,"abm2":39,"aem2":39,"ama2":40,"aba2":41,"aea2":41,
      "fmm2":42,"fdd2":43,"imm2":44,"iba2":45,"ima2":46,"p2/m2/m2/m":47,"pmmm":47,"p2/n2/n2/n":48,
      "pnnn":48,"p2/c2/c2/m":49,"pccm":49,"p2/b2/a2/n":50,"pban":50,"p21/m2/m2/a":51,"pmma":51,
      "p2/n21/n2/a":52,"pnna":52,"p2/m2/n21/a":53,"pmna":53,"p21/c2/c2/a":54,"pcca":54,
      "p21/b21/a2/m":55,"pbam":55,"p21/c21/c2/n":56,"pccn":56,"p2/b21/c21/m":57,"pbcm":57,
      "p21/n21/n2/m":58,"pnnm":58,"p21/m21/m2/n":59,"pmmn":59,"p21/b2/c21/n":60,"pbcn":60,
      "p21/b21/c21/a":61,"pbca":61,"p21/n21/m21/a":62,"pbnm":62,"pcmn":62,"pmcn":62,"pmnb":62,
      "pnam":62,"pnma":62,"c2/m2/c21/m":63,"cmcm":63,"c2/m2/c21/a":64,"c2/m2/c21/e":64,"cmca":64,
      "cmce":64,"c2/m2/m2/m":65,"cmmm":65,"c2/c2/c2/m":66,"cccm":66,"c2/m2/m2/a":67,"c2/m2/m2/e":67,
      "cmma":67,"cmme":67,"c2/c2/c2/a":68,"c2/c2/c2/e":68,"ccca":68,"ccce":68,"f2/m2/m2/m":69,
      "fmmm":69,"f2/d2/d2/d":70,"fddd":70,"i2/m2/m2/m":71,"immm":71,"i2/b2/a2/m":72,"ibam":72,
      "i21/b21/c21/a":73,"ibca":73,"i21/m21/m21/a":74,"imma":74,"p4":75,"p41":76,"p42":77,"p43":78,
      "i4":79,"i41":80,"p-4":81,"i-4":82,"p4/m":83,"p42/m":84,"p4/n":85,"p42/n":86,"i4/m":87,
      "i41/a":88,"p422":89,"p4212":90,"p4122":91,"p41212":92,"p4222":93,"p42212":94,"p4322":95,
      "p43212":96,"i422":97,"i4122":98,"p4mm":99,"p4bm":100,"p42cm":101,"p42nm":102,"p4cc":103,
      "p4nc":104,"p42mc":105,"p42bc":106,"i4mm":107,"i4cm":108,"i41md":109,"i41cd":110,"p-42m":111,
      "p-42c":112,"p-421m":113,"p-421c":114,"p-4m2":115,"p-4c2":116,"p-4b2":117,"p-4n2":118,
      "i-4m2":119,"i-4c2":120,"i-42m":121,"i-42d":122,"p4/m2/m2/m":123,"p4/mmm":123,"p4/m2/c2/c":124,
      "p4/mcc":124,"p4/n2/b2/m":125,"p4/nbm":125,"p4/n2/n2/c":126,"p4/nnc":126,"p4/m21/b2/m":127,
      "p4/mbm":127,"p4/m21/n2/c":128,"p4/mnc":128,"p4/n21/m2/m":129,"p4/nmm":129,"p4/n21/c2/c":130,
      "p4/ncc":130,"p42/m2/m2/c":131,"p42/mmc":131,"p42/m2/c2/m":132,"p42/mcm":132,"p42/n2/b2/c":133,
      "p42/nbc":133,"p42/n2/n2/m":134,"p42/nnm":134,"p42/m21/b2/c":135,"p42/mbc":135,
      "p42/m21/n2/m":136,"p42/mnm":136,"p42/n21/m2/c":137,"p42/nmc":137,"p42/n21/c2/m":138,
      "p42/ncm":138,"i4/m2/m2/m":139,"i4/mmm":139,"i4/m2/c2/m":140,"i4/mcm":140,"i41/a2/m2/d":141,
      "i41/amd":141,"i41/a2/c2/d":142,"i41/acd":142,"p3":143,"p31":144,"p32":145,"r3":146,"r3h":146,
      "p-3":147,"r-3":148,"r-3h":148,"p312":149,"p321":150,"p3112":151,"p3121":152,"p3212":153,
      "p3221":154,"r32":155,"r32h":155,"p3m1":156,"p31m":157,"p3c1":158,"p31c":159,"r3m":160,
      "r3mh":160,"r3c":161,"r3ch":161,"p-312/m":162,"p-31m":162,"p-312/c":163,"p-31c":163,
      "p-32/m1":164,"p-3m1":164,"p-32/c1":165,"p-3c1":165,"r-32/m":166,"r-3m":166,"r-3mh":166,
      "r-32/c":167,"r-3c":167,"r-3ch":167,"p6":168,"p61":169,"p65":170,"p62":171,"p64":172,"p63":173,
      "p-6":174,"p6/m":175,"p63/m":176,"p622":177,"p6122":178,"p6522":179,"p6222":180,"p6422":181,
      "p6322":182,"p6mm":183,"p6cc":184,"p63cm":185,"p63mc":186,"p-6m2":187,"p-6c2":188,"p-62m":189,
      "p-62c":190,"p6/m2/m2/m":191,"p6/mmm":191,"p6/m2/c2/c":192,"p6/mcc":192,"p63/m2/c2/m":193,
      "p63/mcm":193,"p63/m2/m2/c":194,"p63/mmc":194,"p23":195,"f23":196,"i23":197,"p213":198,
      "i213":199,"p2/m-3":200,"pm-3":200,"p2/n-3":201,"pn-3":201,"f2/m-3":202,"fm-3":202,"f2/d-3":203,
      "fd-3":203,"i2/m-3":204,"im-3":204,"p21/a-3":205,"pa-3":205,"i21/a-3":206,"ia-3":206,"p432":207,
      "p4232":208,"f432":209,"f4132":210,"i432":211,"p4332":212,"p4132":213,"i4132":214,"p-43m":215,
      "f-43m":216,"i-43m":217,"p-43n":218,"f-43c":219,"i-43d":220,"p4/m-32/m":221,"pm-3m":221,
      "p4/n-32/n":222,"pn-3n":222,"p42/m-32/n":223,"pm-3n":223,"p42/n-32/m":224,"pn-3m":224,
      "f4/m-32/m":225,"fm-3m":225,"f4/m-32/c":226,"fm-3c":226,"f41/d-32/m":227,"fd-3m":227,
      "f41/d-32/c":228,"fd-3c":228,"i4/m-32/m":229,"im-3m":229,"i41/a-32/d":230,"ia-3d":230
    },
    hm_symbols: [
      null,
      "P1","P-1","P2","P21","C2","Pm","Pc","Cm","Cc","P2/m","P21/m","C2/m","P2/c","P21/c","C2/c",
      "P222","P2221","P21212","P212121","C2221","C222","F222","I222","I212121","Pmm2","Pmc21","Pcc2",
      "Pma2","Pca21","Pnc2","Pmn21","Pba2","Pna21","Pnn2","Cmm2","Cmc21","Ccc2","Amm2","Aem2","Ama2",
      "Aea2","Fmm2","Fdd2","Imm2","Iba2","Ima2","Pmmm","Pnnn","Pccm","Pban","Pmma","Pnna","Pmna",
      "Pcca","Pbam","Pccn","Pbcm","Pnnm","Pmmn","Pbcn","Pbca","Pnma","Cmcm","Cmce","Cmmm","Cccm",
      "Cmme","Ccce","Fmmm","Fddd","Immm","Ibam","Ibca","Imma","P4","P41","P42","P43","I4","I41",
      "P-4","I-4","P4/m","P42/m","P4/n","P42/n","I4/m","I41/a","P422","P4212","P4122","P41212",
      "P4222","P42212","P4322","P43212","I422","I4122","P4mm","P4bm","P42cm","P42nm","P4cc","P4nc",
      "P42mc","P42bc","I4mm","I4cm","I41md","I41cd","P-42m","P-42c","P-421m","P-421c","P-4m2",
      "P-4c2","P-4b2","P-4n2","I-4m2","I-4c2","I-42m","I-42d","P4/mmm","P4/mcc","P4/nbm","P4/nnc",
      "P4/mbm","P4/mnc","P4/nmm","P4/ncc","P42/mmc","P42/mcm","P42/nbc","P42/nnm","P42/mbc","P42/mnm",
      "P42/nmc","P42/ncm","I4/mmm","I4/mcm","I41/amd","I41/acd","P3","P31","P32","R3","P-3","R-3",
      "P312","P321","P3112","P3121","P3212","P3221","R32","P3m1","P31m","P3c1","P31c","R3m","R3c",
      "P-31m","P-31c","P-3m1","P-3c1","R-3m","R-3c","P6","P61","P65","P62","P64","P63","P-6","P6/m",
      "P63/m","P622","P6122","P6522","P6222","P6422","P6322","P6mm","P6cc","P63cm","P63mc","P-6m2",
      "P-6c2","P-62m","P-62c","P6/mmm","P6/mcc","P63/mcm","P63/mmc","P23","F23","I23","P213","I213",
      "Pm-3","Pn-3","Fm-3","Fd-3","Im-3","Pa-3","Ia-3","P432","P4232","F432","F4132","I432","P4332",
      "P4132","I4132","P-43m","F-43m","I-43m","P-43n","F-43c","I-43d","Pm-3m","Pn-3n","Pm-3n",
      "Pn-3m","Fm-3m","Fm-3c","Fd-3m","Fd-3c","Im-3m","Ia-3d"
    ],
    point_groups: [
      null,
      "1","-1","2","2","2","m","m","m","m","2/m","2/m","2/m","2/m","2/m","2/m",
      "222","222","222","222","222","222","222","222","222",
      "mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2","mm2",
      "mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm","mmm",
      "4","4","4","4","4","4","-4","-4","4/m","4/m","4/m","4/m","4/m","4/m",
      "422","422","422","422","422","422","422","422","422","422",
      "4mm","4mm","4mm","4mm","4mm","4mm","4mm","4mm","4mm","4mm","4mm","4mm",
      "-42m","-42m","-42m","-42m","-42m","-42m","-42m","-42m","-42m","-42m","-42m","-42m",
      "4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm","4/mmm",
      "3","3","3","3","-3","-3","32","32","32","32","32","32","32","3m","3m","3m","3m","3m","3m","-3m","-3m","-3m","-3m","-3m","-3m",
      "6","6","6","6","6","6","-6","6/m","6/m","622","622","622","622","622","622","6mm","6mm","6mm","6mm","-6m2","-6m2","-6m2","-6m2","6/mmm","6/mmm","6/mmm","6/mmm",
      "23","23","23","23","23","m-3","m-3","m-3","m-3","m-3","m-3","m-3","432","432","432","432","432","432","432","432","-43m","-43m","-43m","-43m","-43m","-43m","m-3m","m-3m","m-3m","m-3m","m-3m","m-3m","m-3m","m-3m","m-3m","m-3m"
    ]
  };
  /* @xm-standalone-end */

  const CENTERING_VECTORS = {
    P: [[0.0, 0.0, 0.0]],
    A: [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5]],
    B: [[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]],
    C: [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
    I: [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    F: [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    R: [[0.0, 0.0, 0.0], [2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0]]
  };

  const CENTERING_PRIMITIVE_COLS = {
    P: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    A: [[1.0, 0.0, 0.0], [0.0, 0.5, -0.5], [0.0, 0.5, 0.5]],
    B: [[0.5, 0.0, -0.5], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]],
    C: [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]],
    I: [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 0.5]],
    F: [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    R: [
      [2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0],
      [1.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0],
      [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    ]
  };

  const ORGANIC_VALENCE = {
    H: 1, B: 3, C: 4, N: 3, O: 2, F: 1, Si: 4, P: 3, S: 2, Cl: 1, Br: 1, I: 1
  };
  const TRIPLE_MAX_DIST = { "C:C": 1.24, "C:N": 1.20, "N:N": 1.16, "C:O": 1.17 };
  const DOUBLE_MAX_DIST = {
    "C:C": 1.44, "C:O": 1.30, "C:N": 1.36, "N:N": 1.32, "N:O": 1.28,
    "O:O": 1.28, "C:S": 1.70, "O:S": 1.54, "O:P": 1.56
  };

  const SUPPORTED_EXPORT_FORMATS = new Set([
    "ase", "cif", "extxyz", "poscar", "pymatgen", "vasp", "xyz"
  ]);
  const STRICT_ORDERED_FORMATS = new Set(["extxyz", "poscar", "vasp", "xyz"]);

  /* ======================================================================
   * 1. Fundamental Math, Vector, Matrix & Python-Parity Helpers
   * ====================================================================== */

  function modPos(x, m) {
    const r = x % m;
    return r < 0 ? r + m : (r === 0 ? 0 : r);
  }

  function pyRound(x) {
    if (!Number.isFinite(x)) return x;
    const fl = Math.floor(x);
    const diff = x - fl;
    if (Math.abs(diff - 0.5) <= 1e-15) {
      return modPos(fl, 2) === 0 ? fl : fl + 1;
    }
    const r = Math.round(x);
    return r === 0 ? 0 : r;
  }

  function gcd2(a, b) {
    let x = Math.abs(Math.trunc(a));
    let y = Math.abs(Math.trunc(b));
    while (y !== 0) {
      const t = x % y;
      x = y;
      y = t;
    }
    return x;
  }

  function gcd3(a, b, c) {
    return gcd2(gcd2(a, b), c);
  }

  function cleanFracScalar(v, tol) {
    const eps = tol === undefined ? 1e-9 : tol;
    let w = modPos(v, 1.0);
    if (Math.abs(w - 1.0) <= eps || Math.abs(w) <= eps) w = 0.0;
    return w;
  }

  function cleanFracVec(vec, tol) {
    return [
      cleanFracScalar(vec[0], tol),
      cleanFracScalar(vec[1], tol),
      cleanFracScalar(vec[2], tol)
    ];
  }

  function cleanFracRows(rows, tol) {
    return rows.map((r) => cleanFracVec(r, tol));
  }

  function dot3(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function norm3(v) {
    return Math.hypot(v[0], v[1], v[2]);
  }

  function cross3(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]
    ];
  }

  function vecAdd3(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  }

  function vecSub3(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }

  function matVec3(m, v) {
    return [
      m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
      m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
      m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]
    ];
  }

  function vecMat3(v, m) {
    return [
      v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
      v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
      v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2]
    ];
  }

  function transpose3x3(m) {
    return [
      [m[0][0], m[1][0], m[2][0]],
      [m[0][1], m[1][1], m[2][1]],
      [m[0][2], m[1][2], m[2][2]]
    ];
  }

  function matMul3x3(a, b) {
    const out = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0]
    ];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
      }
    }
    return out;
  }

  function eye3() {
    return [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ];
  }

  function matEqual3x3(a, b) {
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        if (a[i][j] !== b[i][j]) return false;
      }
    }
    return true;
  }

  function det3x3(m) {
    if (!Array.isArray(m) || m.length !== 3) {
      throw new Error("Expected a 3x3 matrix for det3x3.");
    }
    return (
      m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
      m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
      m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    );
  }

  function inv3x3(m) {
    if (!Array.isArray(m) || m.length !== 3) return null;
    const c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    const c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    const c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    const det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-14) return null;
    const invDet = 1.0 / det;
    return [
      [c00 * invDet, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * invDet, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * invDet],
      [c01 * invDet, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * invDet, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * invDet],
      [c02 * invDet, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * invDet, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * invDet]
    ];
  }

  function invSmallGram(gram) {
    const n = gram.length;
    if (n === 1) {
      const d = gram[0][0];
      if (!Number.isFinite(d) || Math.abs(d) <= 1e-18) return null;
      return [[1.0 / d]];
    }
    if (n === 2) {
      const det = gram[0][0] * gram[1][1] - gram[0][1] * gram[1][0];
      if (!Number.isFinite(det) || Math.abs(det) <= 1e-18) return null;
      return [
        [gram[1][1] / det, -gram[0][1] / det],
        [-gram[1][0] / det, gram[0][0] / det]
      ];
    }
    if (n === 3) {
      const det = det3x3(gram);
      if (!Number.isFinite(det) || Math.abs(det) <= 1e-18) return null;
      return inv3x3(gram);
    }
    return null;
  }

  function cellToCellpar(cell) {
    if (!Array.isArray(cell) || cell.length !== 3) {
      throw new Error("cellToCellpar requires a 3x3 lattice matrix.");
    }
    const va = cell[0];
    const vb = cell[1];
    const vc = cell[2];
    const a = norm3(va);
    const b = norm3(vb);
    const c = norm3(vc);
    if (a <= 1e-12 || b <= 1e-12 || c <= 1e-12) {
      throw new Error("Cannot compute cell parameters from zero-length cell vectors.");
    }
    const cosAl = Math.max(-1.0, Math.min(1.0, dot3(vb, vc) / (b * c)));
    const cosBe = Math.max(-1.0, Math.min(1.0, dot3(va, vc) / (a * c)));
    const cosGa = Math.max(-1.0, Math.min(1.0, dot3(va, vb) / (a * b)));
    const alpha = (Math.acos(cosAl) * 180.0) / Math.PI;
    const beta = (Math.acos(cosBe) * 180.0) / Math.PI;
    const gamma = (Math.acos(cosGa) * 180.0) / Math.PI;
    const out = [a, b, c, alpha, beta, gamma];
    Object.defineProperties(out, {
      a: { value: a, enumerable: false },
      b: { value: b, enumerable: false },
      c: { value: c, enumerable: false },
      alpha: { value: alpha, enumerable: false },
      beta: { value: beta, enumerable: false },
      gamma: { value: gamma, enumerable: false }
    });
    return out;
  }

  function cellparToCell(aOrArr, b, c, alpha, beta, gamma) {
    let la = aOrArr;
    let lb = b;
    let lc = c;
    let lAlpha = alpha === undefined ? 90.0 : alpha;
    let lBeta = beta === undefined ? 90.0 : beta;
    let lGamma = gamma === undefined ? 90.0 : gamma;
    if (Array.isArray(aOrArr)) {
      la = aOrArr[0];
      lb = aOrArr[1];
      lc = aOrArr[2];
      lAlpha = aOrArr[3] === undefined ? 90.0 : aOrArr[3];
      lBeta = aOrArr[4] === undefined ? 90.0 : aOrArr[4];
      lGamma = aOrArr[5] === undefined ? 90.0 : aOrArr[5];
    } else if (aOrArr && typeof aOrArr === "object") {
      la = aOrArr.a;
      lb = aOrArr.b;
      lc = aOrArr.c;
      lAlpha = aOrArr.alpha === undefined ? 90.0 : aOrArr.alpha;
      lBeta = aOrArr.beta === undefined ? 90.0 : aOrArr.beta;
      lGamma = aOrArr.gamma === undefined ? 90.0 : aOrArr.gamma;
    }
    la = Number(la);
    lb = Number(lb);
    lc = Number(lc);
    lAlpha = Number(lAlpha);
    lBeta = Number(lBeta);
    lGamma = Number(lGamma);
    if (
      !(la > 0.0 && lb > 0.0 && lc > 0.0) ||
      !(lAlpha > 0.0 && lAlpha < 180.0 && lBeta > 0.0 && lBeta < 180.0 && lGamma > 0.0 && lGamma < 180.0)
    ) {
      throw new Error("Cell lengths must be > 0 and angles strictly within (0, 180) deg.");
    }
    const al = (lAlpha * Math.PI) / 180.0;
    const be = (lBeta * Math.PI) / 180.0;
    const ga = (lGamma * Math.PI) / 180.0;
    const cosAl = Math.abs(Math.cos(al)) < 1e-14 ? 0.0 : Math.cos(al);
    const cosBe = Math.abs(Math.cos(be)) < 1e-14 ? 0.0 : Math.cos(be);
    const cosGa = Math.abs(Math.cos(ga)) < 1e-14 ? 0.0 : Math.cos(ga);
    const volFactor =
      1.0 - cosAl * cosAl - cosBe * cosBe - cosGa * cosGa + 2.0 * cosAl * cosBe * cosGa;
    if (volFactor <= 1e-12) {
      throw new Error("Cell angles do not form a valid 3D parallelepiped (zero volume).");
    }
    const sinGa = Math.sin(ga);
    const va = [la, 0.0, 0.0];
    const vb = [lb * cosGa, lb * sinGa, 0.0];
    const cx = lc * cosBe;
    let cy = (lc * (cosAl - cosBe * cosGa)) / sinGa;
    if (Math.abs(cy) < 1e-14) cy = 0.0;
    const cz = (lc * Math.sqrt(volFactor)) / sinGa;
    return [va, vb, [cx, cy, cz]];
  }

  /* ======================================================================
   * 2. LLL Lattice Basis Reduction & Exact Nonorthogonal MIC
   * ====================================================================== */

  function gramSchmidtRows(mat) {
    const nVec = mat.length;
    const ortho = mat.map(() => [0.0, 0.0, 0.0]);
    const mu = Array.from({ length: nVec }, (_, r) =>
      Array.from({ length: nVec }, (__, c) => (r === c ? 1.0 : 0.0))
    );
    for (let i = 0; i < nVec; i++) {
      const vec = [mat[i][0], mat[i][1], mat[i][2]];
      for (let j = 0; j < i; j++) {
        const denom = dot3(ortho[j], ortho[j]);
        if (denom > 1e-18) {
          mu[i][j] = dot3(mat[i], ortho[j]) / denom;
          vec[0] -= mu[i][j] * ortho[j][0];
          vec[1] -= mu[i][j] * ortho[j][1];
          vec[2] -= mu[i][j] * ortho[j][2];
        }
      }
      ortho[i] = vec;
    }
    return { ortho, mu };
  }

  function lllReduceWithTransformJS(basis, delta) {
    const dVal = delta === undefined ? 0.75 : Number(delta);
    if (!Number.isFinite(dVal) || dVal <= 0.25 || dVal >= 1.0) {
      throw new Error("LLL delta parameter must lie strictly within (0.25, 1.0).");
    }
    if (!Array.isArray(basis) || basis.length < 1 || basis.length > 3) {
      throw new Error("Expected (M, 3) lattice basis with 1 <= M <= 3.");
    }
    const nVec = basis.length;
    const red = basis.map((row) => {
      if (!Array.isArray(row) || row.length !== 3) {
        throw new Error("Each lattice basis vector must have length 3.");
      }
      const r = [Number(row[0]), Number(row[1]), Number(row[2])];
      if (!Number.isFinite(r[0]) || !Number.isFinite(r[1]) || !Number.isFinite(r[2])) {
        throw new Error("Lattice basis must be finite.");
      }
      return r;
    });
    const uMat = Array.from({ length: nVec }, (_, r) =>
      Array.from({ length: nVec }, (__, c) => (r === c ? 1 : 0))
    );
    if (nVec <= 1) return { reduced: red, transform: uMat };

    let k = 1;
    let iters = 0;
    while (k < nVec && iters < 1000) {
      iters++;
      let gs = gramSchmidtRows(red);
      for (let j = k - 1; j >= 0; j--) {
        const q = pyRound(gs.mu[k][j]);
        if (q !== 0) {
          for (let d = 0; d < 3; d++) red[k][d] -= q * red[j][d];
          for (let c = 0; c < nVec; c++) uMat[k][c] -= q * uMat[j][c];
          gs = gramSchmidtRows(red);
        }
      }
      const lhs = dot3(gs.ortho[k], gs.ortho[k]);
      const muPrev = gs.mu[k][k - 1];
      const rhs = (dVal - muPrev * muPrev) * dot3(gs.ortho[k - 1], gs.ortho[k - 1]);
      if (lhs < rhs) {
        const tmpR = red[k];
        red[k] = red[k - 1];
        red[k - 1] = tmpR;
        const tmpU = uMat[k];
        uMat[k] = uMat[k - 1];
        uMat[k - 1] = tmpU;
        k = Math.max(k - 1, 1);
      } else {
        k += 1;
      }
    }
    return { reduced: red, transform: uMat };
  }

  function lllReduceJS(basis, delta) {
    return lllReduceWithTransformJS(basis, delta).reduced;
  }

  function enumerateIntegerShifts(bounds) {
    const dim = bounds.length;
    if (dim === 1) {
      const out = [];
      for (let i = -bounds[0]; i <= bounds[0]; i++) out.push([i]);
      return out;
    }
    if (dim === 2) {
      const out = [];
      for (let i = -bounds[0]; i <= bounds[0]; i++) {
        for (let j = -bounds[1]; j <= bounds[1]; j++) {
          out.push([i, j]);
        }
      }
      return out;
    }
    const out = [];
    for (let i = -bounds[0]; i <= bounds[0]; i++) {
      for (let j = -bounds[1]; j <= bounds[1]; j++) {
        for (let k = -bounds[2]; k <= bounds[2]; k++) {
          out.push([i, j, k]);
        }
      }
    }
    return out;
  }

  function preparePeriodicMetric(cell, pbc) {
    if (!cell) return null;
    const flags = Array.isArray(pbc) ? pbc : [true, true, true];
    const active = [];
    for (let ax = 0; ax < 3; ax++) {
      if (flags[ax]) active.push(ax);
    }
    if (!active.length) return null;
    const basisP = lllReduceJS(active.map((ax) => cell[ax]));
    const m = basisP.length;
    const gram = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (__, j) => dot3(basisP[i], basisP[j]))
    );
    const gInv = invSmallGram(gram);
    if (!gInv) {
      throw new Error("Periodic lattice vectors are linearly dependent (singular cell).");
    }
    return { active, basisP, gram, gInv };
  }

  function evalBatchMIC(vectors, metric) {
    const { basisP, gInv } = metric;
    const m = basisP.length;
    const nVecs = vectors.length;
    if (nVecs === 0) return [];

    const vPerpList = new Array(nVecs);
    const w0List = new Array(nVecs);
    const w0SqList = new Float64Array(nVecs);
    let rSqMax = 0.0;

    for (let idx = 0; idx < nVecs; idx++) {
      const v = vectors[idx];
      const dotB = new Array(m);
      for (let a = 0; a < m; a++) dotB[a] = dot3(v, basisP[a]);
      const fracP = new Array(m);
      const rFrac = new Array(m);
      for (let a = 0; a < m; a++) {
        let s = 0.0;
        for (let b = 0; b < m; b++) s += dotB[b] * gInv[b][a];
        fracP[a] = s;
        rFrac[a] = s - pyRound(s);
      }
      const inPlane = [0.0, 0.0, 0.0];
      const w0 = [0.0, 0.0, 0.0];
      for (let a = 0; a < m; a++) {
        inPlane[0] += fracP[a] * basisP[a][0];
        inPlane[1] += fracP[a] * basisP[a][1];
        inPlane[2] += fracP[a] * basisP[a][2];
        w0[0] += rFrac[a] * basisP[a][0];
        w0[1] += rFrac[a] * basisP[a][1];
        w0[2] += rFrac[a] * basisP[a][2];
      }
      vPerpList[idx] = [v[0] - inPlane[0], v[1] - inPlane[1], v[2] - inPlane[2]];
      w0List[idx] = w0;
      const sq = dot3(w0, w0);
      w0SqList[idx] = sq;
      if (sq > rSqMax) rSqMax = sq;
    }

    const bounds = new Array(m);
    for (let a = 0; a < m; a++) {
      const dg = Math.max(gInv[a][a], 0.0);
      bounds[a] = Math.ceil(0.5 + Math.sqrt(dg * rSqMax) + 1e-9);
    }
    const shifts = enumerateIntegerShifts(bounds);
    const nShifts = shifts.length;
    const shiftCart = new Array(nShifts);
    const shiftSq = new Float64Array(nShifts);
    for (let s = 0; s < nShifts; s++) {
      const sh = shifts[s];
      const sc = [0.0, 0.0, 0.0];
      for (let a = 0; a < m; a++) {
        sc[0] += sh[a] * basisP[a][0];
        sc[1] += sh[a] * basisP[a][1];
        sc[2] += sh[a] * basisP[a][2];
      }
      shiftCart[s] = sc;
      shiftSq[s] = dot3(sc, sc);
    }

    const out = new Array(nVecs);
    for (let idx = 0; idx < nVecs; idx++) {
      const w0 = w0List[idx];
      const wSq = w0SqList[idx];
      let bestSq = Infinity;
      let bestS = 0;
      for (let s = 0; s < nShifts; s++) {
        const sc = shiftCart[s];
        const dSq = wSq + 2.0 * (w0[0] * sc[0] + w0[1] * sc[1] + w0[2] * sc[2]) + shiftSq[s];
        if (dSq < bestSq) {
          bestSq = dSq;
          bestS = s;
        }
      }
      const vp = vPerpList[idx];
      const bsc = shiftCart[bestS];
      out[idx] = [vp[0] + w0[0] + bsc[0], vp[1] + w0[1] + bsc[1], vp[2] + w0[2] + bsc[2]];
    }
    return out;
  }

  function minimumImageVectorJS(cellOrDr, pbcOrCell, drOrPbc) {
    let cell = cellOrDr;
    let pbc = pbcOrCell;
    let dr = drOrPbc;
    // Support defensive fallback if caller passed (dr, cell, pbc)
    if (
      Array.isArray(pbcOrCell) &&
      pbcOrCell.length === 3 &&
      Array.isArray(pbcOrCell[0]) &&
      typeof pbcOrCell[0][0] === "number" &&
      (!Array.isArray(cellOrDr) || !Array.isArray(cellOrDr[0]) || Array.isArray(drOrPbc) && typeof drOrPbc[0] === "boolean")
    ) {
      dr = cellOrDr;
      cell = pbcOrCell;
      pbc = drOrPbc;
    }
    if (!Array.isArray(dr)) {
      throw new Error("minimumImageVectorJS requires a 3-vector or (K, 3) vector array.");
    }
    const isBatch = dr.length === 0 || Array.isArray(dr[0]);
    const list = isBatch ? dr : [dr];
    if (list.length === 0) return [];
    const metric = preparePeriodicMetric(cell, pbc);
    if (!metric) {
      const copied = list.map((v) => [Number(v[0]), Number(v[1]), Number(v[2])]);
      return isBatch ? copied : copied[0];
    }
    const solved = evalBatchMIC(list, metric);
    return isBatch ? solved : solved[0];
  }

  function wignerSeitzDiameterJS(cell, pbc) {
    const metric = preparePeriodicMetric(cell, pbc === undefined ? [true, true, true] : pbc);
    if (!metric) return Infinity;
    const { basisP, gInv } = metric;
    const m = basisP.length;
    let rGuess = Infinity;
    for (let a = 0; a < m; a++) {
      const nrm = norm3(basisP[a]);
      if (nrm < rGuess) rGuess = nrm;
    }
    const bounds = new Array(m);
    for (let a = 0; a < m; a++) {
      bounds[a] = Math.ceil(Math.sqrt(Math.max(gInv[a][a], 0.0)) * rGuess + 1.0);
    }
    const shifts = enumerateIntegerShifts(bounds);
    let minLen = Infinity;
    for (const sh of shifts) {
      let anyNz = false;
      for (let a = 0; a < m; a++) {
        if (sh[a] !== 0) {
          anyNz = true;
          break;
        }
      }
      if (!anyNz) continue;
      const vec = [0.0, 0.0, 0.0];
      for (let a = 0; a < m; a++) {
        vec[0] += sh[a] * basisP[a][0];
        vec[1] += sh[a] * basisP[a][1];
        vec[2] += sh[a] * basisP[a][2];
      }
      const len = norm3(vec);
      if (len < minLen) minLen = len;
    }
    return minLen;
  }

  function bestFractionalShiftJS(fracCoords, axes) {
    const shift = [0.0, 0.0, 0.0];
    if (!Array.isArray(fracCoords) || fracCoords.length === 0) return shift;
    const axList = Array.isArray(axes) ? axes : [0, 1];
    for (const ax of axList) {
      if (ax < 0 || ax >= 3) continue;
      const fs = fracCoords.map((f) => modPos(f[ax], 1.0)).sort((a, b) => a - b);
      let widestIdx = 0;
      let widestGap = -1.0;
      for (let i = 0; i < fs.length; i++) {
        const nextVal = i + 1 < fs.length ? fs[i + 1] : fs[0] + 1.0;
        const gap = nextVal - fs[i];
        if (gap > widestGap) {
          widestGap = gap;
          widestIdx = i;
        }
      }
      const cut = modPos(fs[widestIdx] + 0.5 * widestGap, 1.0);
      shift[ax] = cut === 0 ? 0.0 : -cut;
    }
    return shift;
  }

  /* ======================================================================
   * 3. Element Lookup, Structure Normalization & Hill Formula Formatting
   * ====================================================================== */

  function canonicalElementSymbol(identifier) {
    if (typeof identifier === "boolean" || identifier === null || identifier === undefined) {
      throw new Error("Invalid element identifier: " + String(identifier));
    }
    if (typeof identifier === "number" && Number.isInteger(identifier)) {
      if (identifier >= 1 && identifier < ELEM_SYMBOLS.length) {
        return ELEM_SYMBOLS[identifier];
      }
      throw new Error("Unknown atomic number: " + identifier);
    }
    const str = String(identifier).trim();
    if (/^\d+$/.test(str)) {
      const z = parseInt(str, 10);
      if (z >= 1 && z < ELEM_SYMBOLS.length) return ELEM_SYMBOLS[z];
      throw new Error("Unknown atomic number: " + str);
    }
    const canon = SYMBOL_LOWER_TO_CANON[str.toLowerCase()];
    if (!canon) throw new Error("Unknown element symbol: " + str);
    return canon;
  }

  function getCovalentRadiusJS(sym, tables) {
    const canon = canonicalElementSymbol(sym);
    const z = SYMBOL_TO_Z[canon];
    if (tables) {
      const elemMap = tables.elementsTable || tables.elements_table || (!Array.isArray(tables) ? tables : null);
      if (elemMap && elemMap[canon] && Number.isFinite(elemMap[canon].cov)) {
        return Number(elemMap[canon].cov);
      }
      const ptArr = Array.isArray(tables)
        ? tables
        : (Array.isArray(tables.periodicTable) ? tables.periodicTable : (Array.isArray(tables.periodic_table) ? tables.periodic_table : null));
      if (ptArr && z && ptArr[z - 1] && Number.isFinite(ptArr[z - 1].cov)) {
        return Number(ptArr[z - 1].cov);
      }
    }
    return z ? ELEM_COV_RADII[z] : 1.20;
  }

  function resolveSpaceGroupTable(sgTable) {
    if (sgTable && sgTable.specs) return sgTable;
    if (sgTable && sgTable.spacegroupsTable && sgTable.spacegroupsTable.specs) {
      return sgTable.spacegroupsTable;
    }
    if (sgTable && sgTable.spacegroups_table && sgTable.spacegroups_table.specs) {
      return sgTable.spacegroups_table;
    }
    if (sgTable && sgTable.sgTable && sgTable.sgTable.specs) {
      return sgTable.sgTable;
    }
    if (root && root.__XM_SPACEGROUPS__ && root.__XM_SPACEGROUPS__.specs) {
      return root.__XM_SPACEGROUPS__;
    }
    if (
      root &&
      root.XMStudioBridge &&
      root.XMStudioBridge.payload &&
      root.XMStudioBridge.payload.spacegroups_table &&
      root.XMStudioBridge.payload.spacegroups_table.specs
    ) {
      return root.XMStudioBridge.payload.spacegroups_table;
    }
    return DEFAULT_SG_TABLE;
  }

  function makeBondRecord(i, j, order, shift, stereo) {
    const sh = Array.isArray(shift) ? [ shift[0] | 0, shift[1] | 0, shift[2] | 0 ] : [0, 0, 0];
    const ord = Number.isFinite(Number(order)) ? Number(order) : 1.0;
    const st = stereo ? String(stereo) : "none";
    const arr = [i | 0, j | 0, ord, sh];
    Object.defineProperties(arr, {
      i: { value: i | 0, enumerable: false },
      j: { value: j | 0, enumerable: false },
      order: { value: ord, enumerable: false },
      shift: { value: sh, enumerable: false },
      stereo: { value: st, enumerable: false }
    });
    return arr;
  }

  function normalizeSiteSpeciesList(rawSpecies, nAtoms) {
    if (!rawSpecies) return null;
    if (!Array.isArray(rawSpecies) || rawSpecies.length !== nAtoms) {
      throw new Error("site_species length must match atom count.");
    }
    const normalized = [];
    const majoritySymbols = [];
    const totalOccs = [];
    for (let i = 0; i < nAtoms; i++) {
      const entry = rawSpecies[i];
      if (!entry || typeof entry !== "object") {
        throw new Error("site_species[" + i + "] must be a species->occupancy object.");
      }
      const merged = Object.create(null);
      for (const [rawSym, rawW] of Object.entries(entry)) {
        const canon = canonicalElementSymbol(rawSym);
        const w = Number(rawW);
        if (!Number.isFinite(w) || w <= 0.0) {
          throw new Error("Invalid occupancy weight for " + canon + " at site " + i);
        }
        merged[canon] = (merged[canon] || 0.0) + w;
      }
      const keys = Object.keys(merged);
      if (keys.length === 0) {
        throw new Error("site_species[" + i + "] cannot be empty.");
      }
      let tot = 0.0;
      for (const k of keys) tot += merged[k];
      if (tot > 1.0 + 1e-5) {
        throw new Error("Total site occupancy at site " + i + " exceeds 1.0 (" + tot.toFixed(6) + ").");
      }
      keys.sort((a, b) => {
        const wa = Math.round(merged[a] * 1e12);
        const wb = Math.round(merged[b] * 1e12);
        if (wb !== wa) return wb - wa;
        return a < b ? -1 : (a > b ? 1 : 0);
      });
      const cleanObj = {};
      for (const k of keys) cleanObj[k] = merged[k];
      normalized.push(cleanObj);
      majoritySymbols.push(keys[0]);
      totalOccs.push(Math.min(tot, 1.0));
    }
    return { normalized, majoritySymbols, totalOccs };
  }

  function formatFormulaJS(structOrSymbols, opts) {
    const options = opts || {};
    const reduceFormula = Boolean(options.reduceFormula ?? options.reduce_formula ?? false);
    const useOccupancies = Boolean(options.useOccupancies ?? options.use_occupancies ?? false);

    let symbols = [];
    let siteSpecies = null;
    let occupancies = null;
    if (Array.isArray(structOrSymbols)) {
      symbols = structOrSymbols;
    } else if (structOrSymbols && typeof structOrSymbols === "object") {
      symbols = Array.isArray(structOrSymbols.symbols) ? structOrSymbols.symbols : [];
      siteSpecies = structOrSymbols.site_species ||
        (structOrSymbols.metadata && structOrSymbols.metadata.site_species) ||
        null;
      occupancies = structOrSymbols.occupancies ||
        (structOrSymbols.metadata && structOrSymbols.metadata.occupancies) ||
        null;
    }
    if (!symbols.length) return "";

    if (useOccupancies && (siteSpecies || occupancies)) {
      const fCounts = Object.create(null);
      if (siteSpecies) {
        for (const sp of siteSpecies) {
          for (const [sym, occ] of Object.entries(sp)) {
            fCounts[sym] = (fCounts[sym] || 0.0) + Number(occ);
          }
        }
      } else if (occupancies) {
        for (let i = 0; i < symbols.length; i++) {
          const sym = symbols[i];
          fCounts[sym] = (fCounts[sym] || 0.0) + Number(occupancies[i]);
        }
      }
      const allKeys = Object.keys(fCounts);
      let ordered;
      if (Object.prototype.hasOwnProperty.call(fCounts, "C")) {
        ordered = ["C"];
        if (Object.prototype.hasOwnProperty.call(fCounts, "H")) ordered.push("H");
        ordered.push(...allKeys.filter((k) => k !== "C" && k !== "H").sort());
      } else {
        ordered = allKeys.sort();
      }
      const parts = [];
      for (const sym of ordered) {
        const val = fCounts[sym];
        if (Math.abs(val - Math.round(val)) < 1e-2) {
          const iv = Math.round(val);
          parts.push(iv > 1 ? sym + String(iv) : sym);
        } else {
          parts.push(sym + Number(val.toPrecision(3)).toString());
        }
      }
      return parts.join("");
    }

    const counts = Object.create(null);
    for (const sym of symbols) counts[sym] = (counts[sym] || 0) + 1;
    const keys = Object.keys(counts);
    if (reduceFormula && keys.length > 0) {
      let div = counts[keys[0]];
      for (let i = 1; i < keys.length; i++) div = gcd2(div, counts[keys[i]]);
      if (div > 1) {
        for (const k of keys) counts[k] = Math.trunc(counts[k] / div);
      }
    }
    let ordered;
    if (Object.prototype.hasOwnProperty.call(counts, "C")) {
      ordered = ["C"];
      if (Object.prototype.hasOwnProperty.call(counts, "H")) ordered.push("H");
      ordered.push(...keys.filter((k) => k !== "C" && k !== "H").sort());
    } else {
      ordered = keys.sort();
    }
    return ordered.map((sym) => (counts[sym] > 1 ? sym + String(counts[sym]) : sym)).join("");
  }

  function normalizeStructureJS(raw) {
    if (!raw || typeof raw !== "object") {
      throw new Error("Expected a structure object.");
    }
    const inSymbols = Array.isArray(raw.symbols) ? raw.symbols : [];
    let symbols = inSymbols.map((s) => canonicalElementSymbol(s));
    const nAtoms = symbols.length;
    const positions = Array.isArray(raw.positions)
      ? raw.positions.map((p) => [Number(p[0]), Number(p[1]), Number(p[2])])
      : [];
    if (positions.length !== nAtoms) {
      throw new Error("Expected positions length " + nAtoms + ", got " + positions.length + ".");
    }
    const cell = Array.isArray(raw.cell) && raw.cell.length === 3
      ? raw.cell.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])])
      : null;
    const rawPbc = Array.isArray(raw.pbc) && raw.pbc.length === 3
      ? raw.pbc
      : [Boolean(cell), Boolean(cell), Boolean(cell)];
    const pbc = [Boolean(rawPbc[0]), Boolean(rawPbc[1]), Boolean(rawPbc[2])];

    const metaIn = (raw.metadata && typeof raw.metadata === "object") ? { ...raw.metadata } : {};
    let rawSiteIds = raw.site_ids !== undefined && raw.site_ids !== null
      ? raw.site_ids
      : (Array.isArray(metaIn.site_ids) && metaIn.site_ids.length === nAtoms ? metaIn.site_ids : null);
    const siteIds = Array.isArray(rawSiteIds) && rawSiteIds.length === nAtoms
      ? rawSiteIds.map((v) => Math.trunc(Number(v)))
      : Array.from({ length: nAtoms }, (_, idx) => idx);

    let occupancies = Array.isArray(raw.occupancies) && raw.occupancies.length === nAtoms
      ? raw.occupancies.map(Number)
      : (Array.isArray(metaIn.occupancies) && metaIn.occupancies.length === nAtoms
          ? metaIn.occupancies.map(Number)
          : null);

    let siteSpecies = null;
    const rawSp = raw.site_species !== undefined
      ? raw.site_species
      : (metaIn.site_species !== undefined ? metaIn.site_species : null);
    if (rawSp !== null && rawSp !== undefined) {
      const spInfo = normalizeSiteSpeciesList(rawSp, nAtoms);
      siteSpecies = spInfo.normalized;
      symbols = spInfo.majoritySymbols;
      occupancies = spInfo.totalOccs;
    }

    const rawSd = raw.selective_dynamics !== undefined && raw.selective_dynamics !== null
      ? raw.selective_dynamics
      : (Array.isArray(metaIn.selective_dynamics) && metaIn.selective_dynamics.length === nAtoms
          ? metaIn.selective_dynamics
          : null);
    const selectiveDynamics = Array.isArray(rawSd) && rawSd.length === nAtoms
      ? rawSd.map((row) => [Boolean(row[0]), Boolean(row[1]), Boolean(row[2])])
      : null;

    delete metaIn.site_ids;
    delete metaIn.occupancies;
    delete metaIn.site_species;
    delete metaIn.selective_dynamics;

    const atomLabels = Array.isArray(raw.atom_labels) && raw.atom_labels.length === nAtoms
      ? raw.atom_labels.map(String)
      : null;
    const charges = Array.isArray(raw.charges) && raw.charges.length === nAtoms
      ? raw.charges.map(Number)
      : null;
    let magneticMoments = null;
    if (Array.isArray(raw.magnetic_moments) && raw.magnetic_moments.length === nAtoms) {
      magneticMoments = Array.isArray(raw.magnetic_moments[0])
        ? raw.magnetic_moments.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])])
        : raw.magnetic_moments.map(Number);
    }
    const velocities = Array.isArray(raw.velocities) && raw.velocities.length === nAtoms
      ? raw.velocities.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])])
      : null;
    const forces = Array.isArray(raw.forces) && raw.forces.length === nAtoms
      ? raw.forces.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])])
      : null;

    const bonds = Array.isArray(raw.bonds)
      ? raw.bonds.map((b) => {
          if (Array.isArray(b)) {
            return makeBondRecord(b[0], b[1], b[2] ?? 1.0, b[3] || [0, 0, 0]);
          }
          return makeBondRecord(b.i, b.j, b.order ?? 1.0, b.shift || [0, 0, 0], b.stereo);
        })
      : [];

    const energies = {};
    if (raw.energies && typeof raw.energies === "object") {
      for (const [k, v] of Object.entries(raw.energies)) {
        if (Number.isFinite(Number(v))) energies[String(k)] = Number(v);
      }
    }

    const out = {
      name: String(raw.name || formatFormulaJS({ symbols, site_species: siteSpecies, occupancies }) || "structure"),
      symbols,
      positions,
      cell,
      pbc,
      site_ids: siteIds,
      occupancies,
      site_species: siteSpecies,
      selective_dynamics: selectiveDynamics,
      atom_labels: atomLabels,
      charges,
      magnetic_moments: magneticMoments,
      velocities,
      forces,
      bonds,
      energies,
      metadata: metaIn
    };
    if (raw.frames && Array.isArray(raw.frames)) {
      out.frames = raw.frames;
    }
    return out;
  }

  function hasPartialOccupancyJS(struct) {
    if (!struct) return false;
    const sp = struct.site_species || (struct.metadata && struct.metadata.site_species);
    if (Array.isArray(sp)) {
      for (const entry of sp) {
        const vals = Object.values(entry);
        const sum = vals.reduce((a, b) => a + Number(b), 0.0);
        if (vals.length > 1 || sum < 1.0 - 1e-6) return true;
      }
    }
    const occ = struct.occupancies || (struct.metadata && struct.metadata.occupancies);
    if (Array.isArray(occ)) {
      for (const v of occ) {
        if (Number(v) < 1.0 - 1e-6) return true;
      }
    }
    return false;
  }

  /* ======================================================================
   * 4. 230-Space-Group Expansion & Pure-JS Symmetry / Orbit / Niggli Engine
   * ====================================================================== */

  function parseAffineTermJS(expr) {
    const coeff = [0.0, 0.0, 0.0];
    let shift = 0.0;
    const normalized = String(expr).replace(/\s+/g, "").toLowerCase();
    const terms = normalized.match(/[+-]?[^+-]+/g);
    if (!terms || terms.length === 0) {
      throw new Error("Empty affine symop term: " + expr);
    }
    const axisMap = { x: 0, y: 1, z: 2 };
    for (const term of terms) {
      const sign = term.startsWith("-") ? -1.0 : 1.0;
      const body = term.replace(/^[+-]+/, "");
      if (!body) throw new Error("Malformed symop term: " + expr);
      if (Object.prototype.hasOwnProperty.call(axisMap, body)) {
        coeff[axisMap[body]] += sign;
      } else if (body.endsWith("x") || body.endsWith("y") || body.endsWith("z")) {
        const axis = axisMap[body[body.length - 1]];
        const pref = body.slice(0, -1);
        const factor = pref ? Number(pref) : 1.0;
        if (!Number.isFinite(factor)) throw new Error("Invalid coefficient in symop: " + expr);
        coeff[axis] += sign * factor;
      } else if (body.includes("/")) {
        const slashIdx = body.indexOf("/");
        const num = Number(body.slice(0, slashIdx));
        const den = Number(body.slice(slashIdx + 1));
        if (!Number.isFinite(num) || !Number.isFinite(den) || Math.abs(den) < 1e-12) {
          throw new Error("Invalid fraction in symop: " + expr);
        }
        shift += sign * (num / den);
      } else {
        const val = Number(body);
        if (!Number.isFinite(val)) throw new Error("Invalid shift in symop: " + expr);
        shift += sign * val;
      }
    }
    return { coeff, shift };
  }

  function makeSymOpRecord(rot, trans) {
    const rec = { rot, trans };
    Object.defineProperties(rec, {
      0: { value: rot, enumerable: false },
      1: { value: trans, enumerable: false },
      [Symbol.iterator]: {
        value: function* () {
          yield rot;
          yield trans;
        },
        enumerable: false
      }
    });
    return rec;
  }

  function parseSymopStringJS(opStr) {
    const parts = String(opStr).split(",");
    if (parts.length !== 3) return null;
    const rot = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0]
    ];
    const trans = [0, 0, 0];
    try {
      for (let r = 0; r < 3; r++) {
        const { coeff, shift } = parseAffineTermJS(parts[r]);
        rot[r] = coeff;
        trans[r] = cleanFracScalar(shift, 1e-9);
      }
    } catch (_) {
      return null;
    }
    return makeSymOpRecord(rot, trans);
  }

  function opSignatureKey(rot, trans) {
    const parts = new Array(12);
    let p = 0;
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        parts[p++] = Math.round(rot[i][j]);
      }
    }
    for (let i = 0; i < 3; i++) {
      const tw = cleanFracScalar(trans[i], 1e-6);
      parts[p++] = modPos(Math.round(tw * 48.0), 48);
    }
    return parts.join(",");
  }

  function expandGeneratorsJS(centering, genOps) {
    const ops = [];
    const seen = new Set();

    function addOp(rot, trans) {
      const rClean = [
        [Math.round(rot[0][0]), Math.round(rot[0][1]), Math.round(rot[0][2])],
        [Math.round(rot[1][0]), Math.round(rot[1][1]), Math.round(rot[1][2])],
        [Math.round(rot[2][0]), Math.round(rot[2][1]), Math.round(rot[2][2])]
      ];
      const tMod = [
        cleanFracScalar(trans[0], 1e-6),
        cleanFracScalar(trans[1], 1e-6),
        cleanFracScalar(trans[2], 1e-6)
      ];
      const sig = opSignatureKey(rClean, tMod);
      if (!seen.has(sig) && ops.length < 192) {
        seen.add(sig);
        ops.push(makeSymOpRecord(rClean, tMod));
      }
    }

    addOp(eye3(), [0.0, 0.0, 0.0]);
    for (const opS of genOps) {
      if (typeof opS === "string") {
        const parsed = parseSymopStringJS(opS);
        if (parsed) addOp(parsed.rot, parsed.trans);
      } else if (opS && opS.rot && opS.trans) {
        addOp(opS.rot, opS.trans);
      }
    }
    const cVecs = CENTERING_VECTORS[String(centering || "P").toUpperCase()] || CENTERING_VECTORS.P;
    for (const cv of cVecs) {
      addOp(eye3(), cv);
    }

    let idx = 0;
    while (idx < ops.length && ops.length < 192) {
      const rA = ops[idx].rot;
      const tA = ops[idx].trans;
      const snapshotLen = ops.length;
      for (let b = 0; b < snapshotLen; b++) {
        const rB = ops[b].rot;
        const tB = ops[b].trans;
        addOp(matMul3x3(rA, rB), vecAdd3(matVec3(rA, tB), tA));
        addOp(matMul3x3(rB, rA), vecAdd3(matVec3(rB, tA), tB));
      }
      idx++;
    }
    return ops;
  }

  function normalizeHmSymbolJS(sgName) {
    let base = String(sgName || "").trim().replace(/\([^)]*\)/g, "");
    base = base.replace(/[\s_]+/g, "").toLowerCase();
    const colonIdx = base.indexOf(":");
    if (colonIdx >= 0) {
      const suffix = base.slice(colonIdx + 1);
      base = base.slice(0, colonIdx);
      if (suffix === "h" && base.startsWith("r")) {
        base += "h";
      }
    }
    return base;
  }

  function extractOriginChoiceJS(sgName) {
    const cleaned = String(sgName || "").trim().replace(/[\s_]+/g, "").toLowerCase();
    const colonIdx = cleaned.indexOf(":");
    if (colonIdx < 0) return null;
    const suffix = cleaned.slice(colonIdx + 1);
    return (suffix === "1" || suffix === "2") ? suffix : null;
  }

  function crystalSystemFromItNumber(itNum) {
    if (itNum >= 1 && itNum <= 2) return "triclinic";
    if (itNum >= 3 && itNum <= 15) return "monoclinic";
    if (itNum >= 16 && itNum <= 74) return "orthorhombic";
    if (itNum >= 75 && itNum <= 142) return "tetragonal";
    if (itNum >= 143 && itNum <= 167) return "trigonal";
    if (itNum >= 168 && itNum <= 194) return "hexagonal";
    if (itNum >= 195 && itNum <= 230) return "cubic";
    throw new Error("Space group number out of range 1..230: " + itNum);
  }

  function resolveItNumberJS(specOrNumberOrSymbol, table, strict) {
    if (typeof specOrNumberOrSymbol === "boolean") {
      if (strict) throw new Error("Space group identifier cannot be boolean.");
      return null;
    }
    if (typeof specOrNumberOrSymbol === "number" && Number.isInteger(specOrNumberOrSymbol)) {
      if (table.specs[String(specOrNumberOrSymbol)]) return specOrNumberOrSymbol;
      if (strict) throw new Error("Space group number out of range 1..230: " + specOrNumberOrSymbol);
      return null;
    }
    if (typeof specOrNumberOrSymbol === "string") {
      const norm = normalizeHmSymbolJS(specOrNumberOrSymbol);
      if (/^\d+$/.test(norm)) {
        const n = parseInt(norm, 10);
        if (table.specs[String(n)]) return n;
      }
      if (table.hm_to_it && Object.prototype.hasOwnProperty.call(table.hm_to_it, norm)) {
        return table.hm_to_it[norm];
      }
      if (strict) throw new Error("Unknown Hermann-Mauguin space-group symbol: " + specOrNumberOrSymbol);
      return null;
    }
    if (strict) throw new Error("Unsupported space-group identifier: " + String(specOrNumberOrSymbol));
    return null;
  }

  function getSpaceGroupInfoJS(numberOrSymbol, sgTable) {
    const table = resolveSpaceGroupTable(sgTable);
    const itNum = resolveItNumberJS(numberOrSymbol, table, true);
    const spec = table.specs[String(itNum)];
    const hmSymbols = table.hm_symbols || DEFAULT_SG_TABLE.hm_symbols;
    const pointGroups = table.point_groups || DEFAULT_SG_TABLE.point_groups;
    return {
      number: itNum,
      hmSymbol: hmSymbols[itNum],
      hm_symbol: hmSymbols[itNum],
      symbol: hmSymbols[itNum],
      crystalSystem: crystalSystemFromItNumber(itNum),
      crystal_system: crystalSystemFromItNumber(itNum),
      pointGroup: pointGroups[itNum],
      point_group: pointGroups[itNum],
      centering: spec[1],
      order: spec[0],
      hasTwoOrigins: Boolean(table.origin1 && table.origin1[String(itNum)])
    };
  }

  const _cachedOpsO2 = new Map();
  const _cachedOpsO1 = new Map();

  function cloneSymOps(ops) {
    return ops.map((op) =>
      makeSymOpRecord(
        [
          [op.rot[0][0], op.rot[0][1], op.rot[0][2]],
          [op.rot[1][0], op.rot[1][1], op.rot[1][2]],
          [op.rot[2][0], op.rot[2][1], op.rot[2][2]]
        ],
        [op.trans[0], op.trans[1], op.trans[2]]
      )
    );
  }

  function expandSpaceGroupOpsJS(specOrNumberOrSymbol, originChoice, sgTable) {
    // Allow 2-arg call expandSpaceGroupOpsJS(spec, sgTable) when 2nd arg is a table object
    let effOrigin = originChoice;
    let effTable = sgTable;
    if (
      originChoice &&
      typeof originChoice === "object" &&
      !Array.isArray(originChoice) &&
      (originChoice.specs || originChoice.spacegroups_table)
    ) {
      effTable = originChoice;
      effOrigin = null;
    }
    const table = resolveSpaceGroupTable(effTable);

    // Case 1: explicit generator array or [order, centering, generators] or {centering, generators}
    if (Array.isArray(specOrNumberOrSymbol)) {
      if (
        specOrNumberOrSymbol.length === 3 &&
        typeof specOrNumberOrSymbol[0] === "number" &&
        typeof specOrNumberOrSymbol[1] === "string" &&
        Array.isArray(specOrNumberOrSymbol[2])
      ) {
        return expandGeneratorsJS(specOrNumberOrSymbol[1], specOrNumberOrSymbol[2]);
      }
      return expandGeneratorsJS("P", specOrNumberOrSymbol);
    }
    if (specOrNumberOrSymbol && typeof specOrNumberOrSymbol === "object") {
      return expandGeneratorsJS(
        specOrNumberOrSymbol.centering || "P",
        specOrNumberOrSymbol.generators || specOrNumberOrSymbol.ops || []
      );
    }

    const itNum = resolveItNumberJS(specOrNumberOrSymbol, table, true);
    let choiceStr = null;
    if (effOrigin !== null && effOrigin !== undefined) {
      if (typeof effOrigin === "boolean") {
        throw new Error("Invalid originChoice: boolean is not allowed.");
      }
      choiceStr = String(effOrigin).trim();
      if (choiceStr !== "1" && choiceStr !== "2") {
        throw new Error("Invalid originChoice " + String(effOrigin) + "; expected 1 or 2.");
      }
    } else if (typeof specOrNumberOrSymbol === "string") {
      choiceStr = extractOriginChoiceJS(specOrNumberOrSymbol);
    }

    const useDefaultCache = table === DEFAULT_SG_TABLE;
    const key = String(itNum);
    const hasO1 = Boolean(table.origin1 && table.origin1[key]);

    if (choiceStr === "1" && hasO1) {
      if (useDefaultCache && _cachedOpsO1.has(itNum)) {
        return cloneSymOps(_cachedOpsO1.get(itNum));
      }
      const spec1 = table.origin1[key];
      const expanded1 = expandGeneratorsJS(spec1[1], spec1[2]);
      if (useDefaultCache) _cachedOpsO1.set(itNum, expanded1);
      return cloneSymOps(expanded1);
    }
    if (choiceStr === "2" && !hasO1) {
      throw new Error("Space group " + itNum + " does not have an Origin Choice 2 setting.");
    }
    if (useDefaultCache && _cachedOpsO2.has(itNum)) {
      return cloneSymOps(_cachedOpsO2.get(itNum));
    }
    const spec2 = table.specs[key];
    const expanded2 = expandGeneratorsJS(spec2[1], spec2[2]);
    if (useDefaultCache) _cachedOpsO2.set(itNum, expanded2);
    return cloneSymOps(expanded2);
  }

  function lookupSpacegroupCandidatesJS(sgName, sgNumber, sgTable) {
    const table = resolveSpaceGroupTable(sgTable);
    let itNum = null;
    if (sgNumber !== null && sgNumber !== undefined && table.specs[String(sgNumber)]) {
      itNum = Number(sgNumber);
    } else if (sgName && String(sgName).trim()) {
      itNum = resolveItNumberJS(String(sgName), table, false);
    }
    if (itNum === null) return [];
    const origin = extractOriginChoiceJS(sgName || "");
    const hasO1 = Boolean(table.origin1 && table.origin1[String(itNum)]);
    if (origin === "1" && hasO1) {
      return [expandSpaceGroupOpsJS(itNum, 1, table)];
    }
    if (origin === "2" || !hasO1) {
      return [expandSpaceGroupOpsJS(itNum, null, table)];
    }
    return [
      expandSpaceGroupOpsJS(itNum, null, table),
      expandSpaceGroupOpsJS(itNum, 1, table)
    ];
  }

  /* ---- Krivy-Gruber Niggli Reduction ---- */

  function niggliMetrics(cell) {
    const a = dot3(cell[0], cell[0]);
    const b = dot3(cell[1], cell[1]);
    const c = dot3(cell[2], cell[2]);
    const xi = 2.0 * dot3(cell[1], cell[2]);
    const eta = 2.0 * dot3(cell[0], cell[2]);
    const zeta = 2.0 * dot3(cell[0], cell[1]);
    return [a, b, c, xi, eta, zeta];
  }

  function niggliSignStep(xi, eta, zeta, epsG) {
    const vals = [xi, eta, zeta];
    const signs = vals.map((v) => (v > epsG ? 1 : (v < -epsG ? -1 : 0)));
    if (signs[0] * signs[1] * signs[2] === 1) {
      return [
        signs[0] === -1 ? -1 : 1,
        signs[1] === -1 ? -1 : 1,
        signs[2] === -1 ? -1 : 1
      ];
    }
    const mult = [1, 1, 1];
    let zeroIdx = -1;
    for (let i = 0; i < 3; i++) {
      if (signs[i] === 1) mult[i] = -1;
      else if (signs[i] === 0) zeroIdx = i;
    }
    if (mult[0] * mult[1] * mult[2] === -1 && zeroIdx >= 0) {
      mult[zeroIdx] = -1;
    }
    return mult;
  }

  function niggliMatrixWithTransform(cell, eps) {
    const epsVal = eps === undefined ? 1e-5 : Number(eps);
    const { reduced: redLll, transform: uInit } = lllReduceWithTransformJS(cell, 0.75);
    let uMat = uInit.map((r) => [r[0], r[1], r[2]]);
    if (det3x3(redLll) < 0.0) {
      uMat[0] = [-uMat[0][0], -uMat[0][1], -uMat[0][2]];
    }
    const vol = Math.abs(det3x3(cell));
    const epsG = epsVal * Math.pow(vol, 2.0 / 3.0);
    const lt = (x, y) => x < y - epsG;
    const gt = (x, y) => x > y + epsG;
    const eq = (x, y) => Math.abs(x - y) <= epsG;

    for (let iter = 0; iter < 250; iter++) {
      let cur = matMul3x3(uMat, cell);
      let [aM, bM, cM, xi, eta, zeta] = niggliMetrics(cur);
      if (gt(aM, bM) || (eq(aM, bM) && gt(Math.abs(xi), Math.abs(eta)))) {
        uMat = matMul3x3([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], uMat);
        continue;
      }
      if (gt(bM, cM) || (eq(bM, cM) && gt(Math.abs(eta), Math.abs(zeta)))) {
        uMat = matMul3x3([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], uMat);
        continue;
      }
      const [s0, s1, s2] = niggliSignStep(xi, eta, zeta, epsG);
      if (s0 !== 1 || s1 !== 1 || s2 !== 1) {
        uMat = matMul3x3([[s0, 0, 0], [0, s1, 0], [0, 0, s2]], uMat);
        cur = matMul3x3(uMat, cell);
        [aM, bM, cM, xi, eta, zeta] = niggliMetrics(cur);
      }
      if (
        gt(Math.abs(xi), bM) ||
        (eq(xi, bM) && lt(2.0 * eta, zeta)) ||
        (eq(xi, -bM) && lt(zeta, 0.0))
      ) {
        const sgn = xi >= 0.0 ? 1 : -1;
        uMat[2] = [uMat[2][0] - sgn * uMat[1][0], uMat[2][1] - sgn * uMat[1][1], uMat[2][2] - sgn * uMat[1][2]];
        continue;
      }
      if (
        gt(Math.abs(eta), aM) ||
        (eq(eta, aM) && lt(2.0 * xi, zeta)) ||
        (eq(eta, -aM) && lt(zeta, 0.0))
      ) {
        const sgn = eta >= 0.0 ? 1 : -1;
        uMat[2] = [uMat[2][0] - sgn * uMat[0][0], uMat[2][1] - sgn * uMat[0][1], uMat[2][2] - sgn * uMat[0][2]];
        continue;
      }
      if (
        gt(Math.abs(zeta), aM) ||
        (eq(zeta, aM) && lt(2.0 * xi, eta)) ||
        (eq(zeta, -aM) && lt(eta, 0.0))
      ) {
        const sgn = zeta >= 0.0 ? 1 : -1;
        uMat[1] = [uMat[1][0] - sgn * uMat[0][0], uMat[1][1] - sgn * uMat[0][1], uMat[1][2] - sgn * uMat[0][2]];
        continue;
      }
      const sumAll = xi + eta + zeta + aM + bM;
      if (lt(sumAll, 0.0) || (eq(sumAll, 0.0) && gt(2.0 * (aM + eta) + zeta, 0.0))) {
        uMat[2] = [
          uMat[2][0] + uMat[0][0] + uMat[1][0],
          uMat[2][1] + uMat[0][1] + uMat[1][1],
          uMat[2][2] + uMat[0][2] + uMat[1][2]
        ];
        continue;
      }
      break;
    }
    return { niggliCell: matMul3x3(uMat, cell), uMat };
  }

  function requireValidPeriodicCell(struct, tolParam) {
    if (!Number.isFinite(tolParam) || tolParam <= 0.0) {
      throw new Error("Symmetry tolerance must be finite and > 0.");
    }
    if (!struct || !Array.isArray(struct.cell) || struct.cell.length !== 3) {
      throw new Error("Crystallographic symmetry analysis requires a 3D unit cell.");
    }
    const cell = struct.cell.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]);
    if (Math.abs(det3x3(cell)) < 1e-12) {
      throw new Error("Unit cell matrix is singular (zero volume).");
    }
    return cell;
  }

  function sliceStructWithCell(struct, indices, positions, cell, resetSiteIds) {
    const norm = normalizeStructureJS(struct);
    const outMeta = { ...norm.metadata };
    delete outMeta.source_indices;
    delete outMeta.is_boundary_image;
    delete outMeta.canonical_site_ids;
    const baseSids = norm.site_ids;
    const siteIds = resetSiteIds
      ? Array.from({ length: indices.length }, (_, k) => k)
      : indices.map((i) => baseSids[i]);
    return normalizeStructureJS({
      name: norm.name,
      symbols: indices.map((i) => norm.symbols[i]),
      positions,
      cell: cell.map((r) => [r[0], r[1], r[2]]),
      pbc: [norm.pbc[0], norm.pbc[1], norm.pbc[2]],
      site_ids: siteIds,
      occupancies: norm.occupancies ? indices.map((i) => norm.occupancies[i]) : null,
      site_species: norm.site_species ? indices.map((i) => ({ ...norm.site_species[i] })) : null,
      selective_dynamics: norm.selective_dynamics
        ? indices.map((i) => [norm.selective_dynamics[i][0], norm.selective_dynamics[i][1], norm.selective_dynamics[i][2]])
        : null,
      atom_labels: norm.atom_labels ? indices.map((i) => norm.atom_labels[i]) : null,
      charges: norm.charges ? indices.map((i) => norm.charges[i]) : null,
      magnetic_moments: norm.magnetic_moments
        ? indices.map((i) => (Array.isArray(norm.magnetic_moments[i]) ? [...norm.magnetic_moments[i]] : norm.magnetic_moments[i]))
        : null,
      velocities: norm.velocities ? indices.map((i) => [...norm.velocities[i]]) : null,
      forces: norm.forces ? indices.map((i) => [...norm.forces[i]]) : null,
      bonds: [],
      energies: {},
      metadata: outMeta
    });
  }

  function niggliReduceJS(struct, epsOrOpts) {
    let eps = 1e-5;
    if (typeof epsOrOpts === "number") eps = epsOrOpts;
    else if (epsOrOpts && typeof epsOrOpts === "object" && epsOrOpts.eps !== undefined) {
      eps = Number(epsOrOpts.eps);
    }
    const norm = normalizeStructureJS(struct);
    const cell = requireValidPeriodicCell(norm, eps);
    const { niggliCell } = niggliMatrixWithTransform(cell, eps);
    const invN = inv3x3(niggliCell);
    const newPos = norm.positions.map((p) => vecMat3(cleanFracVec(vecMat3(p, invN)), niggliCell));
    return sliceStructWithCell(norm, Array.from({ length: norm.symbols.length }, (_, i) => i), newPos, niggliCell, false);
  }

  function buildSiteSignatures(struct) {
    const n = struct.symbols.length;
    if (struct.site_species) {
      return struct.site_species.map((sp) =>
        Object.keys(sp)
          .sort()
          .map((sym) => sym + ":" + Number(sp[sym]).toFixed(4))
          .join("|")
      );
    }
    if (struct.occupancies) {
      return struct.symbols.map((sym, i) => sym + ":" + Number(struct.occupancies[i]).toFixed(4));
    }
    return struct.symbols.map((sym) => sym + ":1.0000");
  }

  function createVoxelMatcher(fracNiggli, niggliCell, signatures, symprec) {
    const frac = cleanFracRows(fracNiggli);
    const nAtoms = signatures.length;
    const symprecSq = symprec * symprec;
    const invCell = inv3x3(niggliCell);
    const colNorms = [
      Math.hypot(invCell[0][0], invCell[1][0], invCell[2][0]),
      Math.hypot(invCell[0][1], invCell[1][1], invCell[2][1]),
      Math.hypot(invCell[0][2], invCell[1][2], invCell[2][2])
    ];
    const grid = colNorms.map((cn) => {
      const div = Math.floor(1.0 / Math.max(2.5 * symprec * cn, 1e-6));
      return Math.max(1, Math.min(32, div));
    });
    const buckets = new Map();
    for (let idx = 0; idx < nAtoms; idx++) {
      const ix = modPos(Math.floor(frac[idx][0] * grid[0]), grid[0]);
      const iy = modPos(Math.floor(frac[idx][1] * grid[1]), grid[1]);
      const iz = modPos(Math.floor(frac[idx][2] * grid[2]), grid[2]);
      const key = signatures[idx] + "#" + ix + "," + iy + "," + iz;
      let arr = buckets.get(key);
      if (!arr) {
        arr = [];
        buckets.set(key, arr);
      }
      arr.push(idx);
    }

    function findSingle(fPt, sig) {
      const [gx, gy, gz] = grid;
      const bx = modPos(Math.floor(fPt[0] * gx), gx);
      const by = modPos(Math.floor(fPt[1] * gy), gy);
      const bz = modPos(Math.floor(fPt[2] * gz), gz);
      const rx = gx <= 3 ? Array.from({ length: gx }, (_, i) => i) : [modPos(bx - 1, gx), bx, modPos(bx + 1, gx)];
      const ry = gy <= 3 ? Array.from({ length: gy }, (_, i) => i) : [modPos(by - 1, gy), by, modPos(by + 1, gy)];
      const rz = gz <= 3 ? Array.from({ length: gz }, (_, i) => i) : [modPos(bz - 1, gz), bz, modPos(bz + 1, gz)];
      let bestIdx = -1;
      let bestD2 = symprecSq;
      for (const ix of rx) {
        for (const iy of ry) {
          for (const iz of rz) {
            const candList = buckets.get(sig + "#" + ix + "," + iy + "," + iz);
            if (!candList) continue;
            for (const cIdx of candList) {
              const cf = frac[cIdx];
              const df0 = fPt[0] - cf[0] - pyRound(fPt[0] - cf[0]);
              const df1 = fPt[1] - cf[1] - pyRound(fPt[1] - cf[1]);
              const df2 = fPt[2] - cf[2] - pyRound(fPt[2] - cf[2]);
              const dv0 = df0 * niggliCell[0][0] + df1 * niggliCell[1][0] + df2 * niggliCell[2][0];
              const dv1 = df0 * niggliCell[0][1] + df1 * niggliCell[1][1] + df2 * niggliCell[2][1];
              const dv2 = df0 * niggliCell[0][2] + df1 * niggliCell[1][2] + df2 * niggliCell[2][2];
              const d2 = dv0 * dv0 + dv1 * dv1 + dv2 * dv2;
              if (d2 <= bestD2) {
                bestD2 = d2;
                bestIdx = cIdx;
              }
            }
          }
        }
      }
      return bestIdx;
    }

    function matchMapping(rotN, transN, probeIndices) {
      if (nAtoms === 0) return [];
      if (probeIndices) {
        for (const pIdx of probeIndices) {
          const mappedP = cleanFracVec(vecAdd3(matVec3(rotN, frac[pIdx]), transN));
          if (findSingle(mappedP, signatures[pIdx]) < 0) return null;
        }
      }
      const perm = new Array(nAtoms);
      const used = new Uint8Array(nAtoms);
      for (let idx = 0; idx < nAtoms; idx++) {
        const mapped = cleanFracVec(vecAdd3(matVec3(rotN, frac[idx]), transN));
        const hit = findSingle(mapped, signatures[idx]);
        if (hit < 0 || used[hit]) return null;
        used[hit] = 1;
        perm[idx] = hit;
      }
      return perm;
    }

    return { frac, sigs: signatures, nAtoms, matchMapping };
  }

  function makeLinspaceIndices(nTotal, maxCount) {
    const count = Math.min(maxCount, nTotal);
    if (count <= 1) return [0];
    const out = [];
    for (let k = 0; k < count; k++) {
      out.push(Math.trunc((k * (nTotal - 1)) / (count - 1)));
    }
    return out;
  }

  function findPureTranslations(matcher) {
    if (matcher.nAtoms <= 1) {
      return {
        trans: [[0.0, 0.0, 0.0]],
        perms: [Array.from({ length: matcher.nAtoms }, (_, i) => i)]
      };
    }
    const bySig = new Map();
    for (let i = 0; i < matcher.nAtoms; i++) {
      let arr = bySig.get(matcher.sigs[i]);
      if (!arr) {
        arr = [];
        bySig.set(matcher.sigs[i], arr);
      }
      arr.push(i);
    }
    let rarest = null;
    for (const arr of bySig.values()) {
      if (!rarest || arr.length < rarest.length) rarest = arr;
    }
    const anchor = rarest[0];
    const probe = makeLinspaceIndices(rarest.length, 8).map((k) => rarest[k]);
    const ident = eye3();
    const transOut = [[0.0, 0.0, 0.0]];
    const permsOut = [Array.from({ length: matcher.nAtoms }, (_, i) => i)];

    for (let r = 1; r < rarest.length; r++) {
      const candJ = rarest[r];
      const tCand = cleanFracVec(vecSub3(matcher.frac[candJ], matcher.frac[anchor]));
      const perm = matcher.matchMapping(ident, tCand, probe);
      if (perm) {
        const meanDf = [0.0, 0.0, 0.0];
        for (let i = 0; i < matcher.nAtoms; i++) {
          const fp = matcher.frac[perm[i]];
          const fi = matcher.frac[i];
          for (let d = 0; d < 3; d++) {
            const raw = fp[d] - fi[d] - tCand[d];
            meanDf[d] += raw - pyRound(raw);
          }
        }
        meanDf[0] /= matcher.nAtoms;
        meanDf[1] /= matcher.nAtoms;
        meanDf[2] /= matcher.nAtoms;
        transOut.push(cleanFracVec(vecAdd3(tCand, meanDf)));
        permsOut.push(perm);
      }
    }
    return { trans: transOut, perms: permsOut };
  }

  function selectSublatticeBasis(niggliCell, pureTrans, symprec) {
    const volTarget = Math.abs(det3x3(niggliCell)) / pureTrans.length;
    const candVecs = [];
    const minNorm = Math.max(symprec * 2.0, 1e-4);
    for (const tVec of pureTrans) {
      for (let sx = -1; sx <= 1; sx++) {
        for (let sy = -1; sy <= 1; sy++) {
          for (let sz = -1; sz <= 1; sz++) {
            const pt = vecMat3([tVec[0] + sx, tVec[1] + sy, tVec[2] + sz], niggliCell);
            if (norm3(pt) > minNorm) candVecs.push(pt);
          }
        }
      }
    }
    candVecs.sort((a, b) => dot3(a, a) - dot3(b, b));
    const uniq = [];
    for (const vec of candVecs) {
      if (!uniq.some((u) => norm3(vecSub3(vec, u)) <= symprec * 2.0)) {
        uniq.push(vec);
      }
      if (uniq.length >= 48) break;
    }
    if (uniq.length < 3) return null;
    const p0 = uniq[0];
    let p1 = null;
    let p1Idx = 0;
    for (let i = 1; i < uniq.length; i++) {
      if (norm3(cross3(p0, uniq[i])) > 1e-4) {
        p1 = uniq[i];
        p1Idx = i;
        break;
      }
    }
    if (!p1) return null;
    const cross01 = cross3(p0, p1);
    for (let i = p1Idx + 1; i < uniq.length; i++) {
      const detVal = dot3(cross01, uniq[i]);
      if (Math.abs(Math.abs(detVal) - volTarget) <= 0.02 * volTarget) {
        const p2 = detVal > 0.0 ? uniq[i] : [-uniq[i][0], -uniq[i][1], -uniq[i][2]];
        return [p0, p1, p2];
      }
    }
    return null;
  }

  function collapseAtomsOntoCell(struct, primCell, kMult, symprec) {
    const invP = inv3x3(primCell);
    const fracP = cleanFracRows(struct.positions.map((p) => vecMat3(p, invP)));
    const sigs = buildSiteSignatures(struct);
    const nAtoms = struct.symbols.length;
    const assigned = new Uint8Array(nAtoms);
    const clusters = [];
    const tolSq = Math.pow(2.5 * symprec, 2);

    for (let i = 0; i < nAtoms; i++) {
      if (assigned[i]) continue;
      const group = [i];
      assigned[i] = 1;
      for (let j = i + 1; j < nAtoms; j++) {
        if (assigned[j] || sigs[j] !== sigs[i]) continue;
        const df = [
          fracP[j][0] - fracP[i][0] - pyRound(fracP[j][0] - fracP[i][0]),
          fracP[j][1] - fracP[i][1] - pyRound(fracP[j][1] - fracP[i][1]),
          fracP[j][2] - fracP[i][2] - pyRound(fracP[j][2] - fracP[i][2])
        ];
        const dv = vecMat3(df, primCell);
        if (dot3(dv, dv) <= tolSq) {
          assigned[j] = 1;
          group.push(j);
        }
      }
      clusters.push(group);
    }
    if (clusters.length * kMult !== nAtoms) {
      return niggliReduceJS(struct);
    }
    const baseSids = struct.site_ids;
    const items = [];
    for (const grp of clusters) {
      let rep = grp[0];
      for (const idx of grp) {
        if (baseSids[idx] < baseSids[rep]) rep = idx;
      }
      const f0 = fracP[rep];
      const meanRel = [0.0, 0.0, 0.0];
      for (const idx of grp) {
        for (let d = 0; d < 3; d++) {
          const r = fracP[idx][d] - f0[d];
          meanRel[d] += r - pyRound(r);
        }
      }
      meanRel[0] /= grp.length;
      meanRel[1] /= grp.length;
      meanRel[2] /= grp.length;
      items.push({
        rep,
        sid: baseSids[rep],
        frac: cleanFracVec(vecAdd3(f0, meanRel))
      });
    }
    items.sort((a, b) => a.sid - b.sid);
    const reps = items.map((it) => it.rep);
    const cartOut = items.map((it) => vecMat3(it.frac, primCell));
    return sliceStructWithCell(struct, reps, cartOut, primCell, false);
  }

  function findPrimitiveCellJS(struct, symprecOrOpts) {
    let symprec = 1e-3;
    if (typeof symprecOrOpts === "number") symprec = symprecOrOpts;
    else if (symprecOrOpts && typeof symprecOrOpts === "object" && symprecOrOpts.symprec !== undefined) {
      symprec = Number(symprecOrOpts.symprec);
    }
    const norm = normalizeStructureJS(struct);
    const cell = requireValidPeriodicCell(norm, symprec);
    if (norm.symbols.length <= 1) return niggliReduceJS(norm);
    const { niggliCell } = niggliMatrixWithTransform(cell);
    const invN = inv3x3(niggliCell);
    const fracN = cleanFracRows(norm.positions.map((p) => vecMat3(p, invN)));
    const sigs = buildSiteSignatures(norm);
    const matcher = createVoxelMatcher(fracN, niggliCell, sigs, symprec);
    const { trans: pureTrans } = findPureTranslations(matcher);
    const kMult = pureTrans.length;
    if (kMult <= 1 || norm.symbols.length % kMult !== 0) {
      return niggliReduceJS(norm);
    }
    let primCell = selectSublatticeBasis(niggliCell, pureTrans, symprec);
    if (!primCell) return niggliReduceJS(norm);
    primCell = niggliMatrixWithTransform(primCell).niggliCell;
    return collapseAtomsOntoCell(norm, primCell, kMult, symprec);
  }

  function rotationalOrder(rotInt) {
    const det = Math.round(det3x3(rotInt));
    if (det !== -1 && det !== 1) return 0;
    const rProp = det === 1
      ? rotInt
      : rotInt.map((r) => [-r[0], -r[1], -r[2]]);
    let cur = eye3();
    const ident = eye3();
    for (let order = 1; order <= 6; order++) {
      cur = matMul3x3(cur, rProp);
      if (matEqual3x3(cur, ident)) {
        return (order === 1 || order === 2 || order === 3 || order === 4 || order === 6) ? order : 0;
      }
    }
    return 0;
  }

  function candidateLatticeRotations(niggliCell, symprec) {
    const gram = [
      [dot3(niggliCell[0], niggliCell[0]), dot3(niggliCell[0], niggliCell[1]), dot3(niggliCell[0], niggliCell[2])],
      [dot3(niggliCell[1], niggliCell[0]), dot3(niggliCell[1], niggliCell[1]), dot3(niggliCell[1], niggliCell[2])],
      [dot3(niggliCell[2], niggliCell[0]), dot3(niggliCell[2], niggliCell[1]), dot3(niggliCell[2], niggliCell[2])]
    ];
    const gInv = inv3x3(gram);
    const lengths = [Math.sqrt(gram[0][0]), Math.sqrt(gram[1][1]), Math.sqrt(gram[2][2])];
    const lMax = Math.max(lengths[0], lengths[1], lengths[2]) + 2.0 * symprec;
    const bounds = [0, 1, 2].map((i) =>
      Math.min(3, Math.ceil(lMax * Math.sqrt(Math.max(gInv[i][i], 0.0)) + 1e-6))
    );
    const lenTol = Math.max(2.0 * symprec, 1e-3 * Math.min(lengths[0], lengths[1], lengths[2]));
    const colPools = [[], [], []];

    for (let i = -bounds[0]; i <= bounds[0]; i++) {
      for (let j = -bounds[1]; j <= bounds[1]; j++) {
        for (let k = -bounds[2]; k <= bounds[2]; k++) {
          const g = [i, j, k];
          const cv = vecMat3(g, niggliCell);
          const nrm = norm3(cv);
          for (let col = 0; col < 3; col++) {
            if (Math.abs(nrm - lengths[col]) <= lenTol) {
              colPools[col].push({ g, cv });
            }
          }
        }
      }
    }

    const candidates = [];
    for (const p0 of colPools[0]) {
      for (const p1 of colPools[1]) {
        if (Math.abs(dot3(p0.cv, p1.cv) - gram[0][1]) > lenTol * (lengths[0] + lengths[1])) continue;
        for (const p2 of colPools[2]) {
          if (
            Math.abs(dot3(p0.cv, p2.cv) - gram[0][2]) > lenTol * (lengths[0] + lengths[2]) ||
            Math.abs(dot3(p1.cv, p2.cv) - gram[1][2]) > lenTol * (lengths[1] + lengths[2])
          ) {
            continue;
          }
          const rmat = [
            [p0.g[0], p1.g[0], p2.g[0]],
            [p0.g[1], p1.g[1], p2.g[1]],
            [p0.g[2], p1.g[2], p2.g[2]]
          ];
          if (rotationalOrder(rmat) > 0) candidates.push(rmat);
        }
      }
    }
    return candidates;
  }

  function cosetAnchorTargets(sigs, purePerms) {
    const bySig = new Map();
    for (let i = 0; i < sigs.length; i++) {
      let arr = bySig.get(sigs[i]);
      if (!arr) {
        arr = [];
        bySig.set(sigs[i], arr);
      }
      arr.push(i);
    }
    let rarest = null;
    for (const arr of bySig.values()) {
      if (!rarest || arr.length < rarest.length) rarest = arr;
    }
    const visited = new Set();
    const cosetTargets = [];
    for (const candJ of rarest) {
      if (!visited.has(candJ)) {
        cosetTargets.push(candJ);
        for (const pPerm of purePerms) visited.add(pPerm[candJ]);
      }
    }
    const probe = makeLinspaceIndices(rarest.length, 8).map((k) => rarest[k]);
    return { anchor: rarest[0], cosetTargets, probe };
  }

  function discoverNiggliOperations(niggliCell, fracN, sigs, symprec) {
    const candRots = candidateLatticeRotations(niggliCell, symprec);
    if (fracN.length === 0) {
      return {
        ops: candRots.map((r) => ({ rot: r, trans: [0.0, 0.0, 0.0] })),
        perms: candRots.map(() => []),
        pureTrans: [[0.0, 0.0, 0.0]]
      };
    }
    const matcher = createVoxelMatcher(fracN, niggliCell, sigs, symprec);
    const { trans: pureTrans, perms: purePerms } = findPureTranslations(matcher);
    const { anchor, cosetTargets, probe } = cosetAnchorTargets(sigs, purePerms);
    const ident = eye3();
    const opsOut = [];
    const permsOut = [];

    for (const rMat of candRots) {
      if (matEqual3x3(rMat, ident)) {
        for (let p = 0; p < pureTrans.length; p++) {
          opsOut.push({ rot: rMat.map((r) => [...r]), trans: [...pureTrans[p]] });
          permsOut.push(purePerms[p]);
        }
        continue;
      }
      const rotAnchor = matVec3(rMat, matcher.frac[anchor]);
      for (const candJ of cosetTargets) {
        const tTry = cleanFracVec(vecSub3(matcher.frac[candJ], rotAnchor));
        const perm0 = matcher.matchMapping(rMat, tTry, probe);
        if (perm0) {
          const meanDf = [0.0, 0.0, 0.0];
          for (let i = 0; i < matcher.nAtoms; i++) {
            const mapped = vecAdd3(matVec3(rMat, matcher.frac[i]), tTry);
            const fp = matcher.frac[perm0[i]];
            for (let d = 0; d < 3; d++) {
              const raw = fp[d] - mapped[d];
              meanDf[d] += raw - pyRound(raw);
            }
          }
          meanDf[0] /= matcher.nAtoms;
          meanDf[1] /= matcher.nAtoms;
          meanDf[2] /= matcher.nAtoms;
          const t0 = cleanFracVec(vecAdd3(tTry, meanDf));
          for (let p = 0; p < pureTrans.length; p++) {
            const pPerm = purePerms[p];
            opsOut.push({ rot: rMat.map((r) => [...r]), trans: cleanFracVec(vecAdd3(t0, pureTrans[p])) });
            permsOut.push(perm0.map((idx) => pPerm[idx]));
          }
          break;
        }
      }
    }
    return { ops: opsOut, perms: permsOut, pureTrans };
  }

  let _pgSigCache = null;
  let _itaByPgCenterCache = null;

  function ensureSymmetryTables(table) {
    if (_pgSigCache && _itaByPgCenterCache && table === DEFAULT_SG_TABLE) {
      return { pgSigTable: _pgSigCache, itaByPgCenter: _itaByPgCenterCache };
    }
    const pgSigTable = new Map();
    const itaByPgCenter = new Map();
    for (let sgNum = 1; sgNum <= 230; sgNum++) {
      const info = getSpaceGroupInfoJS(sgNum, table);
      const pgKey = info.pointGroup + "|" + info.centering;
      if (!itaByPgCenter.has(pgKey)) itaByPgCenter.set(pgKey, []);
      itaByPgCenter.get(pgKey).push(sgNum);

      const ops = expandSpaceGroupOpsJS(sgNum, null, table);
      const distinct = new Map();
      for (const op of ops) {
        const rk = rotFlatKey(op.rot);
        if (!distinct.has(rk)) distinct.set(rk, op.rot);
      }
      const histKey = rotationHistogramKey(Array.from(distinct.values()));
      pgSigTable.set(histKey, [info.pointGroup, info.crystalSystem]);
    }
    if (table === DEFAULT_SG_TABLE) {
      _pgSigCache = pgSigTable;
      _itaByPgCenterCache = itaByPgCenter;
    }
    return { pgSigTable, itaByPgCenter };
  }

  function rotFlatKey(r) {
    return (
      Math.round(r[0][0]) + "," + Math.round(r[0][1]) + "," + Math.round(r[0][2]) + "," +
      Math.round(r[1][0]) + "," + Math.round(r[1][1]) + "," + Math.round(r[1][2]) + "," +
      Math.round(r[2][0]) + "," + Math.round(r[2][1]) + "," + Math.round(r[2][2])
    );
  }

  function rotationHistogramKey(rotations) {
    const distinct = new Map();
    for (const r of rotations) {
      const rk = rotFlatKey(r);
      if (!distinct.has(rk)) distinct.set(rk, r);
    }
    const counts = new Map();
    for (const r of distinct.values()) {
      const det = Math.round(det3x3(r));
      const tr = Math.round(r[0][0] + r[1][1] + r[2][2]);
      const pairKey = det + ":" + tr;
      counts.set(pairKey, (counts.get(pairKey) || 0) + 1);
    }
    return Array.from(counts.entries())
      .sort((a, b) => {
        const [da, ta] = a[0].split(":").map(Number);
        const [db, tb] = b[0].split(":").map(Number);
        if (da !== db) return da - db;
        return ta - tb;
      })
      .map(([k, c]) => k + "=" + c)
      .join(";");
  }

  function classifyPointGroup(rotations, table) {
    const { pgSigTable } = ensureSymmetryTables(table);
    const key = rotationHistogramKey(rotations);
    return pgSigTable.get(key) || ["1", "triclinic"];
  }

  function detectCenteringLetter(pureTrans) {
    const gotSet = new Set(
      pureTrans.map((t) => {
        const cf = cleanFracVec(t);
        return (
          modPos(Math.round(cf[0] * 12), 12) + "," +
          modPos(Math.round(cf[1] * 12), 12) + "," +
          modPos(Math.round(cf[2] * 12), 12)
        );
      })
    );
    for (const [letter, vecs] of Object.entries(CENTERING_VECTORS)) {
      if (vecs.length !== gotSet.size) continue;
      const allMatch = vecs.every((cv) => {
        const k =
          modPos(Math.round(cv[0] * 12), 12) + "," +
          modPos(Math.round(cv[1] * 12), 12) + "," +
          modPos(Math.round(cv[2] * 12), 12);
        return gotSet.has(k);
      });
      if (allMatch) return letter;
    }
    return null;
  }

  function smithNormalFormInt(matIn) {
    const mRows = matIn.length;
    const nCols = matIn[0].length;
    const aMat = matIn.map((row) => row.map((v) => Math.trunc(v)));
    const uMat = Array.from({ length: mRows }, (_, r) =>
      Array.from({ length: mRows }, (__, c) => (r === c ? 1 : 0))
    );
    const vMat = Array.from({ length: nCols }, (_, r) =>
      Array.from({ length: nCols }, (__, c) => (r === c ? 1 : 0))
    );
    const limit = Math.min(mRows, nCols);

    for (let k = 0; k < limit; k++) {
      for (let iter = 0; iter < 200; iter++) {
        let bestVal = Infinity;
        let pr = -1;
        let pc = -1;
        for (let r = k; r < mRows; r++) {
          for (let c = k; c < nCols; c++) {
            const av = Math.abs(aMat[r][c]);
            if (av > 0 && av < bestVal) {
              bestVal = av;
              pr = r;
              pc = c;
            }
          }
        }
        if (pr < 0) return { dMat: aMat, uMat, vMat };
        if (pr !== k) {
          const tmpA = aMat[k]; aMat[k] = aMat[pr]; aMat[pr] = tmpA;
          const tmpU = uMat[k]; uMat[k] = uMat[pr]; uMat[pr] = tmpU;
        }
        if (pc !== k) {
          for (let r = 0; r < mRows; r++) {
            const t = aMat[r][k]; aMat[r][k] = aMat[r][pc]; aMat[r][pc] = t;
          }
          for (let r = 0; r < nCols; r++) {
            const t = vMat[r][k]; vMat[r][k] = vMat[r][pc]; vMat[r][pc] = t;
          }
        }
        if (aMat[k][k] < 0) {
          for (let c = 0; c < nCols; c++) aMat[k][c] = -aMat[k][c];
          for (let c = 0; c < mRows; c++) uMat[k][c] = -uMat[k][c];
        }
        const piv = aMat[k][k];
        let changed = false;
        for (let r = k + 1; r < mRows; r++) {
          if (aMat[r][k] !== 0) {
            const q = Math.floor(aMat[r][k] / piv);
            for (let c = 0; c < nCols; c++) aMat[r][c] -= q * aMat[k][c];
            for (let c = 0; c < mRows; c++) uMat[r][c] -= q * uMat[k][c];
            if (aMat[r][k] !== 0) changed = true;
          }
        }
        for (let c = k + 1; c < nCols; c++) {
          if (aMat[k][c] !== 0) {
            const q = Math.floor(aMat[k][c] / piv);
            for (let r = 0; r < mRows; r++) aMat[r][c] -= q * aMat[r][k];
            for (let r = 0; r < nCols; r++) vMat[r][c] -= q * vMat[r][k];
            if (aMat[k][c] !== 0) changed = true;
          }
        }
        if (changed) continue;
        let badRow = -1;
        for (let r = k + 1; r < mRows && badRow < 0; r++) {
          for (let c = k + 1; c < nCols; c++) {
            if (modPos(aMat[r][c], piv) !== 0) {
              badRow = r;
              break;
            }
          }
        }
        if (badRow >= 0) {
          for (let c = 0; c < nCols; c++) aMat[k][c] += aMat[badRow][c];
          for (let c = 0; c < mRows; c++) uMat[k][c] += uMat[badRow][c];
          continue;
        }
        break;
      }
    }
    return { dMat: aMat, uMat, vMat };
  }

  function solveSnfShift(aStack, rhsVec, bCol, tol) {
    const { dMat, uMat, vMat } = smithNormalFormInt(aStack);
    const mRows = uMat.length;
    const ySol = [0.0, 0.0, 0.0];
    for (let r = 0; r < mRows; r++) {
      let cVal = 0.0;
      for (let c = 0; c < mRows; c++) cVal += uMat[r][c] * rhsVec[c];
      const dVal = r < 3 ? dMat[r][r] : 0;
      const rem = cVal - pyRound(cVal);
      if (dVal === 0) {
        if (Math.abs(rem) > tol) return null;
      } else {
        ySol[r] = rem / dVal;
      }
    }
    return cleanFracVec(matVec3(bCol, matVec3(vMat, ySol)));
  }

  function verifyShiftedOps(ops, itaOps, shift, tol) {
    const itaByRot = new Map();
    for (const op of itaOps) {
      const rk = rotFlatKey(op.rot);
      if (!itaByRot.has(rk)) itaByRot.set(rk, []);
      itaByRot.get(rk).push(op.trans);
    }
    for (const op of ops) {
      const rk = rotFlatKey(op.rot);
      const taus = itaByRot.get(rk);
      if (!taus) return false;
      const iMinusRShift = vecSub3(shift, matVec3(op.rot, shift));
      const tShifted = vecSub3(op.trans, iMinusRShift);
      let matched = false;
      for (const tau of taus) {
        const d0 = tShifted[0] - tau[0] - pyRound(tShifted[0] - tau[0]);
        const d1 = tShifted[1] - tau[1] - pyRound(tShifted[1] - tau[1]);
        const d2 = tShifted[2] - tau[2] - pyRound(tShifted[2] - tau[2]);
        if (Math.max(Math.abs(d0), Math.abs(d1), Math.abs(d2)) <= tol) {
          matched = true;
          break;
        }
      }
      if (!matched) return false;
    }
    return true;
  }

  function matchOpsToItaSetting(ops, itaOps, centering, genStrings, tol) {
    const eps = tol === undefined ? 2e-2 : tol;
    if (ops.length !== itaOps.length) return null;
    const byRot = new Map();
    for (const op of ops) {
      const rk = rotFlatKey(op.rot);
      if (!byRot.has(rk)) byRot.set(rk, []);
      byRot.get(rk).push(op.trans);
    }
    const itaRots = new Set(itaOps.map((op) => rotFlatKey(op.rot)));
    if (byRot.size !== itaRots.size) return null;
    for (const rk of byRot.keys()) {
      if (!itaRots.has(rk)) return null;
    }
    if (verifyShiftedOps(ops, itaOps, [0.0, 0.0, 0.0], eps)) {
      return [0.0, 0.0, 0.0];
    }

    const bCol = CENTERING_PRIMITIVE_COLS[centering];
    const bInv = inv3x3(bCol);
    const aStack = [];
    const rhsVec = [];
    for (const genS of genStrings) {
      const parsed = parseSymopStringJS(genS);
      if (!parsed) continue;
      const rk = rotFlatKey(parsed.rot);
      if (rk !== "1,0,0,0,1,0,0,0,1") {
        const rTildeF = matMul3x3(matMul3x3(bInv, parsed.rot), bCol);
        const rTilde = rTildeF.map((r) => r.map((v) => pyRound(v)));
        aStack.push(
          [1 - rTilde[0][0], -rTilde[0][1], -rTilde[0][2]],
          [-rTilde[1][0], 1 - rTilde[1][1], -rTilde[1][2]],
          [-rTilde[2][0], -rTilde[2][1], 1 - rTilde[2][2]]
        );
        const rhs = matVec3(bInv, vecSub3(byRot.get(rk)[0], parsed.trans));
        rhsVec.push(rhs[0], rhs[1], rhs[2]);
      }
    }
    if (aStack.length === 0) return [0.0, 0.0, 0.0];
    const shift = solveSnfShift(aStack, rhsVec, bCol, eps);
    if (shift && verifyShiftedOps(ops, itaOps, shift, eps)) return shift;
    return null;
  }

  function primitiveAxisVector(rotInt, order) {
    const det = Math.round(det3x3(rotInt));
    const rProp = det === 1 ? rotInt : rotInt.map((r) => [-r[0], -r[1], -r[2]]);
    const acc = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    let cur = eye3();
    for (let k = 0; k < order; k++) {
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) acc[r][c] += cur[r][c];
      }
      cur = matMul3x3(cur, rProp);
    }
    for (let col = 0; col < 3; col++) {
      const vec = [acc[0][col], acc[1][col], acc[2][col]];
      if (vec[0] !== 0 || vec[1] !== 0 || vec[2] !== 0) {
        const div = Math.max(1, gcd3(vec[0], vec[1], vec[2]));
        let out = [Math.trunc(vec[0] / div), Math.trunc(vec[1] / div), Math.trunc(vec[2] / div)];
        for (const val of out) {
          if (val !== 0) {
            if (val < 0) out = [-out[0], -out[1], -out[2]];
            break;
          }
        }
        return out;
      }
    }
    return null;
  }

  function shortPerpVectors(primCell, axisM, bound) {
    const b = bound === undefined ? 2 : bound;
    const axisCart = vecMat3(axisM, primCell);
    const axisNorm = Math.max(norm3(axisCart), 1e-12);
    const out = [];
    for (let i = -b; i <= b; i++) {
      for (let j = -b; j <= b; j++) {
        for (let k = -b; k <= b; k++) {
          if (i === 0 && j === 0 && k === 0) continue;
          if (gcd3(i, j, k) !== 1) continue;
          const mArr = [i, j, k];
          const vCart = vecMat3(mArr, primCell);
          const vNorm = norm3(vCart);
          if (Math.abs(dot3(vCart, axisCart)) <= 1e-2 * vNorm * axisNorm) {
            out.push({ vNorm, mArr });
          }
        }
      }
    }
    out.sort((x, y) => x.vNorm - y.vNorm);
    return out.map((it) => it.mArr);
  }

  function orientPositive(pMat) {
    const out = pMat.map((r) => [r[0], r[1], r[2]]);
    if (det3x3(out) < 0.0) {
      out[2] = [-out[2][0], -out[2][1], -out[2][2]];
    }
    return out;
  }

  function candidateConventionalTransforms(primCell, primRots, crystalSystem) {
    const axesByOrder = { 2: [], 3: [], 4: [], 6: [] };
    for (const rMat of primRots) {
      const order = rotationalOrder(rMat);
      if (axesByOrder[order]) {
        const axV = primitiveAxisVector(rMat, order);
        if (
          axV &&
          !axesByOrder[order].some(
            (prev) =>
              (axV[0] === prev[0] && axV[1] === prev[1] && axV[2] === prev[2]) ||
              (axV[0] === -prev[0] && axV[1] === -prev[1] && axV[2] === -prev[2])
          )
        ) {
          axesByOrder[order].push(axV);
        }
      }
    }

    const out = [];
    if (crystalSystem === "triclinic") {
      out.push(eye3());
    } else if (crystalSystem === "cubic") {
      const ax3 = axesByOrder[4].length === 3
        ? axesByOrder[4]
        : axesByOrder[2].filter((ax) => {
            const axC = vecMat3(ax, primCell);
            let orthoCnt = 0;
            for (const other of axesByOrder[2]) {
              if (Math.abs(dot3(axC, vecMat3(other, primCell))) < 1e-2) orthoCnt++;
            }
            return orthoCnt >= 2;
          }).slice(0, 3);
      if (ax3.length === 3) {
        const base = orientPositive([ax3[0], ax3[1], ax3[2]]);
        out.push(base);
        out.push(orientPositive([base[1], base[0], [-base[2][0], -base[2][1], -base[2][2]]]));
      }
    } else if (crystalSystem === "tetragonal" && axesByOrder[4].length > 0) {
      const mc = axesByOrder[4][0];
      const perp = shortPerpVectors(primCell, mc);
      for (let idx = 0; idx < Math.min(8, perp.length); idx++) {
        const ma = perp[idx];
        const va = vecMat3(ma, primCell);
        const na = norm3(va);
        for (let jdx = idx + 1; jdx < Math.min(16, perp.length); jdx++) {
          const mb = perp[jdx];
          const vb = vecMat3(mb, primCell);
          if (Math.abs(norm3(vb) - na) <= 1e-2 * na && Math.abs(dot3(va, vb)) <= 1e-2 * na * na) {
            const pCand = orientPositive([ma, mb, mc]);
            const detAbs = Math.round(Math.abs(det3x3(pCand)));
            if (detAbs === 1 || detAbs === 2) {
              out.push(pCand);
              out.push(orientPositive([mb, ma, [-mc[0], -mc[1], -mc[2]]]));
            }
          }
        }
      }
    } else if (crystalSystem === "hexagonal" || crystalSystem === "trigonal") {
      const cList = axesByOrder[6].length > 0 ? axesByOrder[6] : axesByOrder[3];
      if (cList.length > 0) {
        const mc = cList[0];
        const r3List = primRots.filter((r) => rotationalOrder(r) === 3 && Math.round(det3x3(r)) === 1);
        const perp = shortPerpVectors(primCell, mc);
        if (perp.length > 0 && r3List.length > 0) {
          const ma = perp[0];
          let mb = matVec3(r3List[0], ma);
          if (dot3(vecMat3(ma, primCell), vecMat3(mb, primCell)) > 0.0) {
            mb = [-mb[0], -mb[1], -mb[2]];
          }
          const p1 = orientPositive([ma, mb, mc]);
          const detAbs = Math.round(Math.abs(det3x3(p1)));
          if (detAbs === 1 || detAbs === 3) {
            out.push(
              p1,
              orientPositive([[-ma[0], -ma[1], -ma[2]], [-mb[0], -mb[1], -mb[2]], mc]),
              orientPositive([mb, ma, [-mc[0], -mc[1], -mc[2]]])
            );
          }
        }
      }
    } else if (crystalSystem === "orthorhombic" && axesByOrder[2].length >= 3) {
      const a3 = axesByOrder[2].slice(0, 3);
      const perms3 = [
        [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]
      ];
      for (const [i0, i1, i2] of perms3) {
        const pCand = orientPositive([a3[i0], a3[i1], a3[i2]]);
        out.push(pCand);
        out.push(orientPositive([[-pCand[0][0], -pCand[0][1], -pCand[0][2]], [-pCand[1][0], -pCand[1][1], -pCand[1][2]], pCand[2]]));
      }
    } else if (crystalSystem === "monoclinic" && axesByOrder[2].length > 0) {
      const mb = axesByOrder[2][0];
      const perp = shortPerpVectors(primCell, mb);
      const limit = Math.min(6, perp.length);
      for (let ia = 0; ia < limit; ia++) {
        for (let ic = 0; ic < limit; ic++) {
          if (ia === ic) continue;
          let pCand = [perp[ia], mb, perp[ic]];
          const det = Math.round(det3x3(pCand));
          if (Math.abs(det) === 1 || Math.abs(det) === 2) {
            if (det < 0) pCand = [perp[ia], [-mb[0], -mb[1], -mb[2]], perp[ic]];
            if (dot3(vecMat3(pCand[0], primCell), vecMat3(pCand[2], primCell)) <= 1e-4) {
              out.push(pCand);
            }
          }
        }
      }
    }
    return out.length > 0 ? out : [eye3()];
  }

  function expandPrimOpsToConv(primOps, pMat) {
    const detP = Math.round(Math.abs(det3x3(pMat)));
    if (detP < 1 || detP > 4) return { convOps: [], centering: null };
    const pInvT = transpose3x3(inv3x3(pMat));
    const pT = transpose3x3(pMat);
    const cVecs = [[0.0, 0.0, 0.0]];

    if (detP > 1) {
      for (let i = -detP; i <= detP && cVecs.length < detP; i++) {
        for (let j = -detP; j <= detP && cVecs.length < detP; j++) {
          for (let k = -detP; k <= detP && cVecs.length < detP; k++) {
            const fConv = cleanFracVec(matVec3(pInvT, [i, j, k]));
            const dup = cVecs.some((prev) => {
              const d0 = fConv[0] - prev[0] - pyRound(fConv[0] - prev[0]);
              const d1 = fConv[1] - prev[1] - pyRound(fConv[1] - prev[1]);
              const d2 = fConv[2] - prev[2] - pyRound(fConv[2] - prev[2]);
              return Math.max(Math.abs(d0), Math.abs(d1), Math.abs(d2)) < 1e-5;
            });
            if (!dup) cVecs.push(fConv);
          }
        }
      }
    }
    const centering = detectCenteringLetter(cVecs);
    if (!centering) return { convOps: [], centering: null };

    const convOps = [];
    for (const op of primOps) {
      const rCFloat = matMul3x3(matMul3x3(pInvT, op.rot), pT);
      const rCInt = rCFloat.map((r) => r.map((v) => pyRound(v)));
      let maxErr = 0.0;
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          maxErr = Math.max(maxErr, Math.abs(rCFloat[r][c] - rCInt[r][c]));
        }
      }
      if (maxErr > 1e-4) return { convOps: [], centering: null };
      const tC0 = matVec3(pInvT, op.trans);
      for (const cShift of cVecs) {
        convOps.push({ rot: rCInt, trans: cleanFracVec(vecAdd3(tC0, cShift)) });
      }
    }
    return { convOps, centering };
  }

  function tryMatchCandidates(convOps, centering, candidateNumbers, table) {
    for (const sgNum of candidateNumbers) {
      const spec2 = table.specs[String(sgNum)];
      const ita2 = expandSpaceGroupOpsJS(sgNum, null, table);
      const shift2 = matchOpsToItaSetting(convOps, ita2, centering, spec2[2]);
      if (shift2) return { sgNum, shift: shift2 };
      if (table.origin1 && table.origin1[String(sgNum)]) {
        const spec1 = table.origin1[String(sgNum)];
        const ita1 = expandSpaceGroupOpsJS(sgNum, 1, table);
        const shift1 = matchOpsToItaSetting(convOps, ita1, centering, spec1[2]);
        if (shift1) return { sgNum, shift: shift1 };
      }
    }
    return null;
  }

  function identifyItaSpaceGroup(primCell, primOps, pointGroup, crystalSystem, directOps, directCentering, table) {
    const { itaByPgCenter } = ensureSymmetryTables(table);
    const hmSymbols = table.hm_symbols || DEFAULT_SG_TABLE.hm_symbols;

    if (directOps && directCentering) {
      const cands = itaByPgCenter.get(pointGroup + "|" + directCentering) || [];
      const hit = tryMatchCandidates(directOps, directCentering, cands, table);
      if (hit) {
        return {
          sgNum: hit.sgNum,
          sgSym: hmSymbols[hit.sgNum],
          centering: directCentering,
          pMat: eye3(),
          shift: hit.shift
        };
      }
    }

    const primRots = primOps.map((op) => op.rot);
    for (const pMat of candidateConventionalTransforms(primCell, primRots, crystalSystem)) {
      const { convOps, centering } = expandPrimOpsToConv(primOps, pMat);
      if (!centering || convOps.length === 0) continue;
      const cands = itaByPgCenter.get(pointGroup + "|" + centering) || [];
      const hit = tryMatchCandidates(convOps, centering, cands, table);
      if (hit) {
        return {
          sgNum: hit.sgNum,
          sgSym: hmSymbols[hit.sgNum],
          centering,
          pMat,
          shift: hit.shift
        };
      }
    }

    return {
      sgNum: null,
      sgSym: null,
      centering: directCentering || "P",
      pMat: eye3(),
      shift: [0.0, 0.0, 0.0]
    };
  }

  function orbitLetter(rank) {
    const letters = "abcdefghijklmnopqrstuvwxyz";
    if (rank < 26) return letters[rank];
    return letters[Math.trunc(rank / 26) - 1] + letters[rank % 26];
  }

  function computeSiteOrbits(nAtoms, perms) {
    if (nAtoms === 0) {
      return { equivalentAtoms: [], siteMultiplicities: [], wyckoffMultiplicities: [] };
    }
    const parent = Array.from({ length: nAtoms }, (_, i) => i);
    function findRoot(x) {
      let cur = x;
      while (parent[cur] !== cur) {
        parent[cur] = parent[parent[cur]];
        cur = parent[cur];
      }
      return cur;
    }
    for (const perm of perms) {
      for (let i = 0; i < nAtoms; i++) {
        const ra = findRoot(i);
        const rb = findRoot(perm[i]);
        if (ra !== rb) {
          if (ra < rb) parent[rb] = ra;
          else parent[ra] = rb;
        }
      }
    }
    const equiv = Array.from({ length: nAtoms }, (_, i) => findRoot(i));
    const orbitMembers = new Map();
    for (let i = 0; i < nAtoms; i++) {
      const rep = equiv[i];
      if (!orbitMembers.has(rep)) orbitMembers.set(rep, []);
      orbitMembers.get(rep).push(i);
    }
    const mults = equiv.map((rep) => orbitMembers.get(rep).length);
    const sortedReps = Array.from(orbitMembers.keys()).sort((a, b) => {
      const la = orbitMembers.get(a).length;
      const lb = orbitMembers.get(b).length;
      if (la !== lb) return la - lb;
      return a - b;
    });
    const repToTag = new Map();
    sortedReps.forEach((rep, rank) => {
      repToTag.set(rep, String(orbitMembers.get(rep).length) + orbitLetter(rank));
    });
    const wyckoff = equiv.map((rep) => repToTag.get(rep));
    return { equivalentAtoms: equiv, siteMultiplicities: mults, wyckoffMultiplicities: wyckoff };
  }

  function transformNiggliOpsToInput(opsN, uMat) {
    const uT = transpose3x3(uMat);
    const uInvT = transpose3x3(inv3x3(uMat)).map((r) => r.map((v) => pyRound(v)));
    return opsN.map((op) => ({
      rot: matMul3x3(matMul3x3(uT, op.rot), uInvT).map((r) => r.map((v) => pyRound(v))),
      trans: cleanFracVec(matVec3(uT, op.trans))
    }));
  }

  function analyzeSymmetryJS(struct, symprec, sgTable) {
    let tol = 1e-3;
    let tableArg = sgTable;
    if (typeof symprec === "number") {
      tol = symprec;
    } else if (symprec && typeof symprec === "object") {
      if (symprec.specs || symprec.spacegroups_table) {
        tableArg = symprec;
      } else if (symprec.symprec !== undefined) {
        tol = Number(symprec.symprec);
      }
    }
    if (!Number.isFinite(tol) || tol <= 0.0) {
      throw new Error("Symmetry tolerance must be finite and > 0.");
    }
    const norm = normalizeStructureJS(struct);
    const nAtoms = norm.symbols.length;

    // Graceful aperiodic handling when structure has no unit cell
    if (!norm.cell) {
      const eq = Array.from({ length: nAtoms }, (_, i) => i);
      const mults = Array.from({ length: nAtoms }, () => 1);
      const wyck = Array.from({ length: nAtoms }, (_, i) => "1" + orbitLetter(i));
      return {
        isPeriodic: false,
        crystalSystem: "aperiodic",
        crystal_system: "aperiodic",
        pointGroup: "1",
        point_group: "1",
        centering: null,
        spaceGroupNumber: null,
        space_group_number: null,
        spaceGroupSymbol: null,
        space_group_symbol: null,
        rotations: [eye3()],
        translations: [[0.0, 0.0, 0.0]],
        equivalentAtoms: eq,
        equivalent_atoms: eq,
        siteMultiplicities: mults,
        site_multiplicities: mults,
        wyckoffMultiplicities: wyck,
        wyckoff_multiplicities: wyck
      };
    }

    const table = resolveSpaceGroupTable(tableArg);
    const cell = requireValidPeriodicCell(norm, tol);
    const { niggliCell, uMat } = niggliMatrixWithTransform(cell);
    const invN = inv3x3(niggliCell);
    const fracN = nAtoms > 0 ? cleanFracRows(norm.positions.map((p) => vecMat3(p, invN))) : [];
    const sigs = buildSiteSignatures(norm);
    const { ops: opsN, perms, pureTrans: pureN } = discoverNiggliOperations(niggliCell, fracN, sigs, tol);

    const opsInput = transformNiggliOpsToInput(opsN, uMat);
    const rotInList = opsInput.map((op) => op.rot);
    const transInList = opsInput.map((op) => op.trans);
    const uT = transpose3x3(uMat);
    const pureIn = pureN.map((tp) => cleanFracVec(matVec3(uT, tp)));
    const directC = detectCenteringLetter(pureIn);
    const [pointGroup, crystalSystem] = classifyPointGroup(rotInList, table);

    let primCell;
    let primOps;
    if (pureN.length === 1) {
      primCell = niggliCell;
      primOps = opsN;
    } else {
      const primStruct = findPrimitiveCellJS(norm, tol);
      primCell = primStruct.cell;
      const invP = inv3x3(primCell);
      const pFrac = primStruct.symbols.length > 0
        ? cleanFracRows(primStruct.positions.map((p) => vecMat3(p, invP)))
        : [];
      primOps = discoverNiggliOperations(primCell, pFrac, buildSiteSignatures(primStruct), tol).ops;
    }

    const { sgNum, sgSym, centering } = identifyItaSpaceGroup(
      primCell,
      primOps,
      pointGroup,
      crystalSystem,
      directC ? opsInput : null,
      directC,
      table
    );
    const { equivalentAtoms, siteMultiplicities, wyckoffMultiplicities } = computeSiteOrbits(nAtoms, perms);

    return {
      isPeriodic: true,
      crystalSystem,
      crystal_system: crystalSystem,
      pointGroup,
      point_group: pointGroup,
      centering,
      spaceGroupNumber: sgNum,
      space_group_number: sgNum,
      spaceGroupSymbol: sgSym,
      space_group_symbol: sgSym,
      rotations: rotInList,
      translations: transInList,
      equivalentAtoms,
      equivalent_atoms: equivalentAtoms,
      siteMultiplicities,
      site_multiplicities: siteMultiplicities,
      wyckoffMultiplicities,
      wyckoff_multiplicities: wyckoffMultiplicities
    };
  }

  function idealizedCellFromMatrix(cell, crystalSystem) {
    let [aL, bL, cL, alpha, beta, gamma] = cellToCellpar(cell);
    if (crystalSystem === "cubic") {
      const avg = (aL + bL + cL) / 3.0;
      aL = avg; bL = avg; cL = avg;
      alpha = 90.0; beta = 90.0; gamma = 90.0;
    } else if (crystalSystem === "tetragonal") {
      const avg = 0.5 * (aL + bL);
      aL = avg; bL = avg;
      alpha = 90.0; beta = 90.0; gamma = 90.0;
    } else if (crystalSystem === "orthorhombic") {
      alpha = 90.0; beta = 90.0; gamma = 90.0;
    } else if (crystalSystem === "hexagonal" || crystalSystem === "trigonal") {
      const avg = 0.5 * (aL + bL);
      aL = avg; bL = avg;
      alpha = 90.0; beta = 90.0; gamma = 120.0;
    } else if (crystalSystem === "monoclinic") {
      alpha = 90.0; gamma = 90.0;
    }
    return cellparToCell(aL, bL, cL, alpha, beta, gamma);
  }

  function standardizeCellJS(struct, opts) {
    let toPrimitive = false;
    let symprec = 1e-3;
    let sgTable = null;
    if (typeof opts === "boolean") {
      toPrimitive = opts;
    } else if (opts && typeof opts === "object") {
      toPrimitive = Boolean(opts.toPrimitive ?? opts.to_primitive ?? false);
      if (opts.symprec !== undefined) symprec = Number(opts.symprec);
      if (opts.sgTable !== undefined) sgTable = opts.sgTable;
    }
    const table = resolveSpaceGroupTable(sgTable);
    const norm = normalizeStructureJS(struct);
    requireValidPeriodicCell(norm, symprec);
    const prim = findPrimitiveCellJS(norm, symprec);
    const primCell = prim.cell;
    const invP = inv3x3(primCell);

    if (toPrimitive) {
      const stdPrimCell = idealizedCellFromMatrix(primCell, null);
      const frac = prim.symbols.length > 0
        ? cleanFracRows(prim.positions.map((p) => vecMat3(p, invP)))
        : [];
      return sliceStructWithCell(
        prim,
        Array.from({ length: prim.symbols.length }, (_, i) => i),
        frac.map((f) => vecMat3(f, stdPrimCell)),
        stdPrimCell,
        false
      );
    }

    const pFrac = prim.symbols.length > 0
      ? cleanFracRows(prim.positions.map((p) => vecMat3(p, invP)))
      : [];
    const { ops: primOps } = discoverNiggliOperations(primCell, pFrac, buildSiteSignatures(prim), symprec);
    const [pg, cs] = classifyPointGroup(primOps.map((op) => op.rot), table);
    const { centering, pMat, shift } = identifyItaSpaceGroup(primCell, primOps, pg, cs, null, null, table);
    const rawConvCell = matMul3x3(pMat, primCell);
    const stdConvCell = idealizedCellFromMatrix(rawConvCell, cs);
    if (prim.symbols.length === 0) {
      return sliceStructWithCell(prim, [], [], stdConvCell, false);
    }

    const pInvT = transpose3x3(inv3x3(pMat));
    let cVecs = (CENTERING_VECTORS[centering] || CENTERING_VECTORS.P).map((v) => [...v]);
    const detP = Math.round(Math.abs(det3x3(pMat)));
    if (cVecs.length !== detP) {
      cVecs = [[0.0, 0.0, 0.0]];
      for (let i = -detP; i <= detP && cVecs.length < detP; i++) {
        for (let j = -detP; j <= detP && cVecs.length < detP; j++) {
          for (let k = -detP; k <= detP && cVecs.length < detP; k++) {
            const fc = cleanFracVec(matVec3(pInvT, [i, j, k]));
            const dup = cVecs.some((prev) => {
              const d0 = fc[0] - prev[0] - pyRound(fc[0] - prev[0]);
              const d1 = fc[1] - prev[1] - pyRound(fc[1] - prev[1]);
              const d2 = fc[2] - prev[2] - pyRound(fc[2] - prev[2]);
              return Math.max(Math.abs(d0), Math.abs(d1), Math.abs(d2)) < 1e-5;
            });
            if (!dup) cVecs.push(fc);
          }
        }
      }
    }

    const srcIdx = [];
    const convCart = [];
    for (let i = 0; i < prim.symbols.length; i++) {
      const fBase = vecSub3(matVec3(pInvT, pFrac[i]), shift);
      for (const cShift of cVecs) {
        srcIdx.push(i);
        convCart.push(vecMat3(cleanFracVec(vecAdd3(fBase, cShift)), stdConvCell));
      }
    }
    return sliceStructWithCell(prim, srcIdx, convCart, stdConvCell, cVecs.length > 1);
  }

  /* ======================================================================
   * 5. Nonorthogonal MIC Structure Validation (validateStructureJS)
   * ====================================================================== */

  function scanPairClashesJS(norm, clashScale, isPeriodic, wsDiam, tables) {
    const nAtoms = norm.symbols.length;
    if (nAtoms === 0) {
      return { minDist: null, clashes: [], dups: [] };
    }
    const radii = norm.symbols.map((s) => getCovalentRadiusJS(s, tables));
    let maxCov = 0.0;
    for (const r of radii) if (r > maxCov) maxCov = r;
    const searchCut = Math.max(6.0, 2.0 * maxCov * clashScale + 0.5);

    let minDist = Infinity;
    if (isPeriodic && Number.isFinite(wsDiam)) {
      minDist = Math.min(minDist, wsDiam);
    }

    const clashes = [];
    const dups = [];

    // Self-image clashes in tiny periodic cells
    if (isPeriodic && Number.isFinite(wsDiam) && wsDiam <= searchCut) {
      for (let i = 0; i < nAtoms; i++) {
        const thresh = clashScale * (2.0 * radii[i]);
        if (wsDiam < 1e-3) {
          dups.push([i, i, wsDiam]);
          clashes.push([i, i, wsDiam]);
        } else if (wsDiam < thresh) {
          clashes.push([i, i, wsDiam]);
        }
      }
    }

    if (nAtoms >= 2) {
      const metric = isPeriodic ? preparePeriodicMetric(norm.cell, norm.pbc) : null;
      const chunkDiffs = [];
      const chunkPairs = [];

      const flushChunk = () => {
        if (!chunkDiffs.length) return;
        const vecs = metric ? evalBatchMIC(chunkDiffs, metric) : chunkDiffs;
        for (let k = 0; k < vecs.length; k++) {
          const dist = norm3(vecs[k]);
          if (dist < minDist) minDist = dist;
          const [iIdx, jIdx] = chunkPairs[k];
          const thresh = clashScale * (radii[iIdx] + radii[jIdx]);
          if (dist < 1e-3) {
            dups.push([iIdx, jIdx, dist]);
            clashes.push([iIdx, jIdx, dist]);
          } else if (dist < thresh) {
            clashes.push([iIdx, jIdx, dist]);
          }
        }
        chunkDiffs.length = 0;
        chunkPairs.length = 0;
      };

      for (let i = 0; i < nAtoms - 1; i++) {
        const pi = norm.positions[i];
        for (let j = i + 1; j < nAtoms; j++) {
          const pj = norm.positions[j];
          chunkDiffs.push([pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]]);
          chunkPairs.push([i, j]);
          if (chunkDiffs.length >= 4096) flushChunk();
        }
      }
      flushChunk();
    }

    clashes.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
    dups.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
    return {
      minDist: Number.isFinite(minDist) ? minDist : null,
      clashes,
      dups
    };
  }

  function validateStructureJS(struct, opts) {
    const options = opts || {};
    const clashScale = Number(options.clashScale ?? options.clash_scale ?? 0.70);
    const minSelfImageDistance = Number(
      options.minSelfImageDistance ?? options.min_self_image_distance ?? 8.0
    );
    if (!Number.isFinite(clashScale) || clashScale <= 0.0) {
      throw new Error("clashScale must be positive.");
    }
    if (!Number.isFinite(minSelfImageDistance) || minSelfImageDistance <= 0.0) {
      throw new Error("minSelfImageDistance must be positive.");
    }

    const norm = normalizeStructureJS(struct);
    const hasCell = Boolean(norm.cell);
    const anyPbc = Boolean(norm.pbc[0] || norm.pbc[1] || norm.pbc[2]);
    let volume = null;
    let isCellDegenerate = false;
    if (hasCell) {
      const det = det3x3(norm.cell);
      volume = Number.isFinite(det) ? Math.abs(det) : 0.0;
      const lens = [norm3(norm.cell[0]), norm3(norm.cell[1]), norm3(norm.cell[2])];
      if (!Number.isFinite(volume) || volume < 1e-8 || lens.some((l) => !Number.isFinite(l) || l < 1e-6)) {
        isCellDegenerate = true;
      }
    }

    const isPeriodic = hasCell && anyPbc && !isCellDegenerate;
    let wsDiam = null;
    let pbcWarn = false;
    if (isPeriodic) {
      wsDiam = wignerSeitzDiameterJS(norm.cell, norm.pbc);
      pbcWarn = wsDiam < minSelfImageDistance;
    }

    const { minDist, clashes, dups } = scanPairClashesJS(
      norm,
      clashScale,
      isPeriodic,
      wsDiam === null ? Infinity : wsDiam,
      options.tables || options.elementsTable
    );

    const partialOcc = hasPartialOccupancyJS(norm);
    const repMode = String(
      (norm.metadata && norm.metadata.representation_mode) || "atomistic"
    );
    const formula = formatFormulaJS(norm);

    let stoichDelta = null;
    if (options.reference) {
      const refNorm = normalizeStructureJS(options.reference);
      const cCur = Object.create(null);
      const cRef = Object.create(null);
      for (const s of norm.symbols) cCur[s] = (cCur[s] || 0) + 1;
      for (const s of refNorm.symbols) cRef[s] = (cRef[s] || 0) + 1;
      const allSyms = Array.from(new Set([...Object.keys(cCur), ...Object.keys(cRef)])).sort();
      stoichDelta = {};
      for (const sym of allSyms) {
        const diff = (cCur[sym] || 0) - (cRef[sym] || 0);
        if (diff !== 0) stoichDelta[sym] = diff;
      }
    }

    const warnings = [];
    if (isCellDegenerate) {
      warnings.push("Unit cell matrix is singular or degenerate (near-zero volume).");
    }
    if (dups.length > 0) {
      warnings.push(
        "Detected " + dups.length + " duplicate/overlapping site pair(s) (< 1e-3 A)."
      );
    }
    if (clashes.length > 0) {
      warnings.push(
        "Detected " + clashes.length + " covalent clash pair(s) below " +
        clashScale.toFixed(2) + " * (r_cov_i + r_cov_j)."
      );
    }
    if (pbcWarn && wsDiam !== null) {
      warnings.push(
        "Wigner-Seitz self-image diameter (" + wsDiam.toFixed(2) +
        " A) is below " + minSelfImageDistance.toFixed(2) + " A."
      );
    }
    if (partialOcc) {
      warnings.push(
        "Structure has unresolved partial occupancies or site disorder; " +
        "run realize_disordered_supercell() before DFT/MD export."
      );
    }
    if (norm.metadata && norm.metadata.polar_surface_warning) {
      warnings.push("Slab carries an out-of-plane Tasker dipole or polar termination.");
    }
    if (repMode === "schematic") {
      warnings.push(
        "Structure is in 'schematic' mode and should not be used directly as physical DFT/MD coordinates."
      );
    }
    if (norm.metadata && Array.isArray(norm.metadata.defect_warnings)) {
      for (const w of norm.metadata.defect_warnings) warnings.push(String(w));
    }

    const isValid = clashes.length === 0 && dups.length === 0 && !isCellDegenerate;
    const report = {
      isGeometricallyValid: isValid,
      atomCount: norm.symbols.length,
      formula,
      occupancyFormula: formatFormulaJS(norm, { useOccupancies: true }),
      volume,
      isCellDegenerate,
      minDistance: minDist,
      clashingPairs: clashes,
      duplicatePairs: dups,
      wignerSeitzDiameter: wsDiam,
      periodicImageWarning: pbcWarn,
      hasPartialOccupancy: partialOcc,
      representationMode: repMode,
      stoichiometryDelta: stoichDelta,
      warnings,
      disclaimer: VALIDATION_DISCLAIMER
    };
    Object.defineProperties(report, {
      is_geometrically_valid: { value: isValid, enumerable: false },
      atom_count: { value: norm.symbols.length, enumerable: false },
      min_distance: { value: minDist, enumerable: false },
      clashing_pairs: { value: clashes, enumerable: false },
      duplicate_pairs: { value: dups, enumerable: false },
      wigner_seitz_diameter: { value: wsDiam, enumerable: false },
      periodic_image_warning: { value: pbcWarn, enumerable: false },
      has_partial_occupancy: { value: partialOcc, enumerable: false },
      representation_mode: { value: repMode, enumerable: false },
      stoichiometry_delta: { value: stoichDelta, enumerable: false }
    });
    return report;
  }

  /* ======================================================================
   * 6. Bond Inference & Organic Bond-Order Perception (for PDB Dummy-Box Guard)
   * ====================================================================== */

  const NONMETAL_SET = new Set([
    "H","He","B","C","N","O","F","Ne","Si","P","S","Cl","Ar",
    "Ge","As","Se","Br","Kr","Sb","Te","I","Xe","At","Rn","Ts","Og"
  ]);

  function filterSpuriousMetalMetalBondsJS(syms, rawBonds) {
    const n = syms.length;
    const isMetal = syms.map((s) => !NONMETAL_SET.has(s));
    const nmCnt = new Int32Array(n);
    const minNmD = new Float64Array(n).fill(Infinity);
    for (const b of rawBonds) {
      if (isMetal[b.i] && !isMetal[b.j]) {
        nmCnt[b.i]++;
        if (b.d < minNmD[b.i]) minNmD[b.i] = b.d;
      }
      if (isMetal[b.j] && !isMetal[b.i]) {
        nmCnt[b.j]++;
        if (b.d < minNmD[b.j]) minNmD[b.j] = b.d;
      }
    }
    const out = [];
    for (const b of rawBonds) {
      if (isMetal[b.i] && isMetal[b.j]) {
        const isSelfImg = b.i === b.j && (b.s[0] !== 0 || b.s[1] !== 0 || b.s[2] !== 0);
        if (isSelfImg && nmCnt[b.i] >= 2 && b.d > 1.15 * minNmD[b.i]) continue;
        if (nmCnt[b.i] >= 2 && nmCnt[b.j] >= 2 && b.d > 1.22 * Math.min(minNmD[b.i], minNmD[b.j])) continue;
      }
      out.push(makeBondRecord(b.i, b.j, 1.0, b.s));
    }
    return out;
  }

  function inferBondsJS(syms, pos, cell, pbc, scale, tables) {
    const sc = scale === undefined ? DEFAULT_BOND_SCALE : Number(scale);
    const n = syms.length;
    if (n < 2) return [];
    const radii = syms.map((s) => getCovalentRadiusJS(s, tables));
    const usePbc = Boolean(cell && pbc && (pbc[0] || pbc[1] || pbc[2]));
    const rawBonds = [];

    if (!usePbc) {
      for (let i = 0; i < n - 1; i++) {
        const pi = pos[i];
        for (let j = i + 1; j < n; j++) {
          const pj = pos[j];
          const d = Math.hypot(pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]);
          const cut = Math.min(3.6, sc * (radii[i] + radii[j]));
          if (d >= 0.4 && d <= cut) {
            rawBonds.push({ i, j, d, s: [0, 0, 0] });
          }
        }
      }
      return filterSpuriousMetalMetalBondsJS(syms, rawBonds);
    }

    const r0 = pbc[0] ? [-1, 0, 1] : [0];
    const r1 = pbc[1] ? [-1, 0, 1] : [0];
    const r2 = pbc[2] ? [-1, 0, 1] : [0];
    for (let i = 0; i < n; i++) {
      const pi = pos[i];
      for (let j = i; j < n; j++) {
        const pj = pos[j];
        const cut = Math.min(3.6, sc * (radii[i] + radii[j]));
        for (const s0 of r0) {
          for (const s1 of r1) {
            for (const s2 of r2) {
              if (i === j && (s0 < 0 || (s0 === 0 && s1 < 0) || (s0 === 0 && s1 === 0 && s2 <= 0))) {
                continue;
              }
              const sv = vecMat3([s0, s1, s2], cell);
              const d = Math.hypot(
                pj[0] + sv[0] - pi[0],
                pj[1] + sv[1] - pi[1],
                pj[2] + sv[2] - pi[2]
              );
              if (d >= 0.4 && d <= cut) {
                rawBonds.push({ i, j, d, s: [s0, s1, s2] });
              }
            }
          }
        }
      }
    }
    return filterSpuriousMetalMetalBondsJS(syms, rawBonds);
  }

  function inferBondOrdersJS(syms, pos, bonds) {
    if (!bonds || bonds.length === 0) return [];
    const nAtoms = syms.length;
    const degrees = new Int32Array(nAtoms);
    const hasNonOrganic = new Uint8Array(nAtoms);
    const orders = bonds.map((b) => Number(Array.isArray(b) ? b[2] : b.order) || 1.0);
    const dists = bonds.map((b) => {
      const i = Array.isArray(b) ? b[0] : b.i;
      const j = Array.isArray(b) ? b[1] : b.j;
      return norm3(vecSub3(pos[j], pos[i]));
    });

    for (const b of bonds) {
      const i = Array.isArray(b) ? b[0] : b.i;
      const j = Array.isArray(b) ? b[1] : b.j;
      degrees[i]++;
      degrees[j]++;
      if (!ORGANIC_VALENCE[syms[i]] || !ORGANIC_VALENCE[syms[j]]) {
        hasNonOrganic[i] = 1;
        hasNonOrganic[j] = 1;
      }
    }

    const deficits = new Int32Array(nAtoms);
    for (let i = 0; i < nAtoms; i++) {
      deficits[i] = hasNonOrganic[i] ? 0 : Math.max(0, (ORGANIC_VALENCE[syms[i]] || 0) - degrees[i]);
    }

    const tripleCands = [];
    const terminalDoubles = [];
    const interiorDoubles = [];

    for (let idx = 0; idx < bonds.length; idx++) {
      const b = bonds[idx];
      const i = Array.isArray(b) ? b[0] : b.i;
      const j = Array.isArray(b) ? b[1] : b.j;
      const sh = Array.isArray(b) ? (b[3] || [0, 0, 0]) : (b.shift || [0, 0, 0]);
      if ((sh[0] !== 0 || sh[1] !== 0 || sh[2] !== 0) || orders[idx] > 1.0) continue;
      if (hasNonOrganic[i] || hasNonOrganic[j]) continue;
      const key = syms[i] <= syms[j] ? syms[i] + ":" + syms[j] : syms[j] + ":" + syms[i];
      const dist = dists[idx];
      const tLim = TRIPLE_MAX_DIST[key];
      if (tLim !== undefined && dist <= tLim) {
        if (key === "C:O" && !(degrees[i] === 1 && degrees[j] === 1)) {
          // non-CO triple skipped
        } else if (degrees[i] <= 2 && degrees[j] <= 2) {
          tripleCands.push([dist, idx, i, j]);
        }
      }
      const dLim = DOUBLE_MAX_DIST[key];
      if (dLim !== undefined && dist <= dLim) {
        if (degrees[i] === 1 || degrees[j] === 1) terminalDoubles.push([dist, idx, i, j]);
        else interiorDoubles.push([dist, idx, i, j]);
      }
    }

    tripleCands.sort((a, b) => a[0] - b[0]);
    for (const [, idx, u, v] of tripleCands) {
      if (deficits[u] >= 2 && deficits[v] >= 2) {
        orders[idx] = 3.0;
        deficits[u] -= 2;
        deficits[v] -= 2;
      }
    }

    terminalDoubles.sort((a, b) => a[0] - b[0]);
    for (const [, idx, u, v] of terminalDoubles) {
      if (orders[idx] === 1.0 && deficits[u] >= 1 && deficits[v] >= 1) {
        orders[idx] = 2.0;
        deficits[u] -= 1;
        deficits[v] -= 1;
      }
    }

    let active = interiorDoubles.filter((it) => deficits[it[2]] >= 1 && deficits[it[3]] >= 1);
    while (active.length > 0) {
      const degMap = new Map();
      for (const [, , u, v] of active) {
        degMap.set(u, (degMap.get(u) || 0) + 1);
        degMap.set(v, (degMap.get(v) || 0) + 1);
      }
      active.sort((a, b) => {
        const minA = Math.min(degMap.get(a[2]), degMap.get(a[3]));
        const minB = Math.min(degMap.get(b[2]), degMap.get(b[3]));
        if (minA !== minB) return minA - minB;
        const sumA = degMap.get(a[2]) + degMap.get(a[3]);
        const sumB = degMap.get(b[2]) + degMap.get(b[3]);
        if (sumA !== sumB) return sumA - sumB;
        return a[0] - b[0];
      });
      const [, bIdx, u, v] = active[0];
      orders[bIdx] = 2.0;
      deficits[u] -= 1;
      deficits[v] -= 1;
      active = active.filter((it) => it[1] !== bIdx && deficits[it[2]] >= 1 && deficits[it[3]] >= 1);
    }

    return bonds.map((b, idx) => {
      const i = Array.isArray(b) ? b[0] : b.i;
      const j = Array.isArray(b) ? b[1] : b.j;
      const sh = Array.isArray(b) ? (b[3] || [0, 0, 0]) : (b.shift || [0, 0, 0]);
      return makeBondRecord(i, j, orders[idx], sh, b.stereo);
    });
  }

  function isDummyBoxMoleculeJS(syms, pos, cell, pbc, bonds, tables) {
    if (!cell || syms.length === 0) return false;
    const inv = inv3x3(cell);
    const hasPbc = Boolean(pbc && (pbc[0] || pbc[1] || pbc[2]));
    if (!inv || !hasPbc) return true;
    const lens = [norm3(cell[0]), norm3(cell[1]), norm3(cell[2])];
    if (
      syms.length > 1 &&
      Math.abs(lens[0] - 1.0) < 1e-3 &&
      Math.abs(lens[1] - 1.0) < 1e-3 &&
      Math.abs(lens[2] - 1.0) < 1e-3
    ) {
      return true;
    }
    if (
      bonds &&
      bonds.some((b) => {
        const sh = Array.isArray(b) ? b[3] : b.shift;
        return sh && (sh[0] !== 0 || sh[1] !== 0 || sh[2] !== 0);
      })
    ) {
      return false;
    }
    if (lens[0] < 10.0 || lens[1] < 10.0 || lens[2] < 10.0) return false;
    const minF = [Infinity, Infinity, Infinity];
    const maxF = [-Infinity, -Infinity, -Infinity];
    for (const p of pos) {
      const f = vecMat3(p, inv);
      for (let ax = 0; ax < 3; ax++) {
        if (f[ax] < minF[ax]) minF[ax] = f[ax];
        if (f[ax] > maxF[ax]) maxF[ax] = f[ax];
      }
    }
    if (maxF[0] - minF[0] >= 0.60 || maxF[1] - minF[1] >= 0.60 || maxF[2] - minF[2] >= 0.60) {
      return false;
    }
    const pbcBonds = inferBondsJS(syms, pos, cell, [true, true, true], DEFAULT_BOND_SCALE, tables);
    return (
      pbcBonds.length > 0 &&
      pbcBonds.every((b) => b[3][0] === 0 && b[3][1] === 0 && b[3][2] === 0)
    );
  }

  /* ======================================================================
   * 7. Full-Fidelity Client-Side File Parsers (CIF, POSCAR, XYZ/extXYZ, PDB, SDF, CUBE)
   * ====================================================================== */

  function unpackParserArgs(arg1, arg2, arg3) {
    if (typeof arg2 === "string" && typeof arg1 === "string" && !arg1.includes("\n")) {
      return { filename: arg1, text: arg2, opts: arg3 || {} };
    }
    const opts = (arg2 && typeof arg2 === "object") ? arg2 : {};
    return { filename: String(opts.filename || opts.name || ""), text: String(arg1 || ""), opts };
  }

  function stripCifUncertainty(token) {
    const cleaned = String(token || "").trim().replace(/\([^)]*\)/g, "");
    const val = Number(cleaned);
    if (!Number.isFinite(val)) {
      throw new Error("Invalid CIF numeric value: " + token);
    }
    return val;
  }

  function cleanCifElementSymbol(raw) {
    const stripped = String(raw || "").trim().replace(/[^A-Za-z]/g, "");
    if (stripped.length >= 2) {
      const cand2 = stripped[0].toUpperCase() + stripped[1].toLowerCase();
      if (SYMBOL_TO_Z[cand2]) return cand2;
    }
    if (stripped.length >= 1) {
      const cand1 = stripped[0].toUpperCase();
      if (SYMBOL_TO_Z[cand1]) return cand1;
    }
    throw new Error("Unrecognized CIF element symbol: " + raw);
  }

  function tokenizeCifJS(text) {
    const tokens = [];
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    let idx = 0;
    while (idx < lines.length) {
      const line = lines[idx];
      if (line.startsWith(";")) {
        const block = [line.slice(1)];
        idx++;
        while (idx < lines.length && !lines[idx].startsWith(";")) {
          block.push(lines[idx]);
          idx++;
        }
        tokens.push(block.join("\n").trim());
        idx++;
        continue;
      }
      let pos = 0;
      const nLen = line.length;
      while (pos < nLen) {
        const ch = line[pos];
        if (/\s/.test(ch)) {
          pos++;
        } else if (ch === "#") {
          break;
        } else if (ch === "'" || ch === '"') {
          const quote = ch;
          pos++;
          const start = pos;
          while (
            pos < nLen &&
            !(line[pos] === quote && (pos + 1 === nLen || /\s/.test(line[pos + 1])))
          ) {
            pos++;
          }
          tokens.push(line.slice(start, pos));
          pos++;
        } else {
          const start = pos;
          while (pos < nLen && !/\s/.test(line[pos])) pos++;
          tokens.push(line.slice(start, pos));
        }
      }
      idx++;
    }
    return tokens;
  }

  function splitCifDataBlocks(tokens) {
    const blocks = [];
    let curName = "";
    let curTokens = [];
    for (const tok of tokens) {
      if (tok.toLowerCase().startsWith("data_")) {
        if (curTokens.length > 0) blocks.push([curName, curTokens]);
        curName = tok.slice(5);
        curTokens = [];
      } else {
        curTokens.push(tok);
      }
    }
    if (curTokens.length > 0 || blocks.length === 0) {
      blocks.push([curName, curTokens]);
    }
    return blocks;
  }

  function extractCifLoopsAndScalars(tokens) {
    const scalars = Object.create(null);
    const loops = [];
    let i = 0;
    while (i < tokens.length) {
      const tok = tokens[i];
      const low = tok.toLowerCase();
      if (low === "loop_") {
        i++;
        const headers = [];
        while (i < tokens.length && tokens[i].startsWith("_")) {
          headers.push(tokens[i].toLowerCase());
          i++;
        }
        const rows = [];
        const nCols = headers.length;
        while (i < tokens.length) {
          const nxt = tokens[i].toLowerCase();
          if (nxt === "loop_" || nxt.startsWith("_") || nxt.startsWith("data_")) break;
          if (nCols === 0 || i + nCols > tokens.length) {
            i++;
            continue;
          }
          rows.push(tokens.slice(i, i + nCols));
          i += nCols;
        }
        loops.push([headers, rows]);
      } else if (tok.startsWith("_") && i + 1 < tokens.length) {
        scalars[low] = tokens[i + 1];
        i += 2;
      } else {
        i++;
      }
    }
    return { scalars, loops };
  }

  function majoritySpeciesFromMap(spMap) {
    const keys = Object.keys(spMap);
    keys.sort((a, b) => {
      const wa = Math.round(spMap[a] * 1e12);
      const wb = Math.round(spMap[b] * 1e12);
      if (wb !== wa) return wb - wa;
      return a < b ? -1 : (a > b ? 1 : 0);
    });
    return keys[0];
  }

  function speciesMapKey(spMap) {
    return Object.keys(spMap)
      .sort()
      .map((sym) => sym + ":" + Number(spMap[sym]).toFixed(6))
      .join("|");
  }

  function micDistancesSqCif(candFrac, existingFracList, metric) {
    const rawDiffs = existingFracList.map((ef) =>
      vecMat3([candFrac[0] - ef[0], candFrac[1] - ef[1], candFrac[2] - ef[2]], metric.cell)
    );
    const micVecs = evalBatchMIC(rawDiffs, metric);
    return micVecs.map((v) => dot3(v, v));
  }

  function mergeCooccupiedCifSites(fracSites, siteSymbols, siteLabels, siteOccs, cell, speciesMaps) {
    const metric = preparePeriodicMetric(cell, [true, true, true]);
    metric.cell = cell;
    const inMaps = speciesMaps
      ? speciesMaps.map((sp) => ({ ...sp }))
      : siteSymbols.map((sym, i) => {
          const occ = siteOccs ? siteOccs[i] : 1.0;
          if (occ < -1e-6 || occ > 1.0 + 1e-3) {
            throw new Error("Invalid CIF site occupancy " + occ);
          }
          return { [sym]: Math.max(0.0, occ) };
        });

    const outFracs = [];
    const outSyms = [];
    const outLabels = [];
    const outOccs = [];
    const outSpecies = [];

    for (let i = 0; i < fracSites.length; i++) {
      const pos = fracSites[i];
      const sym = siteSymbols[i];
      const lbl = siteLabels[i];
      const spMap = inMaps[i];

      let matchIdx = -1;
      if (outFracs.length > 0) {
        const distsSq = micDistancesSqCif(pos, outFracs, metric);
        let minIdx = 0;
        for (let k = 1; k < distsSq.length; k++) {
          if (distsSq[k] < distsSq[minIdx]) minIdx = k;
        }
        if (distsSq[minIdx] < 1e-4) matchIdx = minIdx;
      }

      if (matchIdx >= 0) {
        const merged = outSpecies[matchIdx];
        for (const [el, w] of Object.entries(spMap)) {
          if (w > 0.0) merged[el] = (merged[el] || 0.0) + Number(w);
        }
        let tot = Object.values(merged).reduce((a, b) => a + b, 0.0);
        if (tot > 1.0 + 1e-3) {
          throw new Error("Total site occupancy " + tot.toFixed(4) + " exceeds 1.0.");
        }
        if (tot > 1.0) {
          for (const k of Object.keys(merged)) merged[k] /= tot;
          tot = 1.0;
        }
        const prevSym = outSyms[matchIdx];
        const majSym = majoritySpeciesFromMap(merged);
        outSyms[matchIdx] = majSym;
        if (majSym !== prevSym && majSym === sym) {
          outLabels[matchIdx] = lbl;
        }
        outOccs[matchIdx] = tot;
      } else {
        const tot = Object.values(spMap).reduce((a, b) => a + b, 0.0);
        if (tot > 1.0 + 1e-3) {
          throw new Error("Total site occupancy " + tot.toFixed(4) + " exceeds 1.0.");
        }
        const cleanSp = {};
        for (const [el, w] of Object.entries(spMap)) {
          if (w > 0.0) cleanSp[el] = tot > 1.0 ? w / tot : Number(w);
        }
        if (Object.keys(cleanSp).length === 0) cleanSp[sym] = 0.0;
        outFracs.push([pos[0], pos[1], pos[2]]);
        outSyms.push(majoritySpeciesFromMap(cleanSp));
        outLabels.push(lbl);
        outOccs.push(Math.min(tot, 1.0));
        outSpecies.push(cleanSp);
      }
    }
    return {
      fracs: outFracs,
      syms: outSyms,
      labels: outLabels,
      occs: outOccs,
      species: outSpecies
    };
  }

  function applyCifSymops(fracSites, siteSymbols, siteLabels, parsedOps, cell, siteOccs, siteSpecies) {
    if (!parsedOps || parsedOps.length === 0) {
      return {
        fracs: fracSites,
        syms: siteSymbols,
        labels: siteLabels,
        occs: siteOccs,
        species: siteSpecies
      };
    }
    const metric = preparePeriodicMetric(cell, [true, true, true]);
    metric.cell = cell;
    const occsIn = siteOccs || siteSymbols.map(() => 1.0);
    const spIn = siteSpecies || siteSymbols.map((s, i) => ({ [s]: occsIn[i] }));

    const expFracs = [];
    const expSyms = [];
    const expLbls = [];
    const expOccs = [];
    const expSp = [];
    const byKeyFrac = new Map();

    function isDup(cand, spKey) {
      const bucket = byKeyFrac.get(spKey);
      if (!bucket || bucket.length === 0) return false;
      const distsSq = micDistancesSqCif(cand, bucket, metric);
      return distsSq.some((d2) => d2 < 1e-4);
    }

    function pushIfUnique(rawPos, sym, lbl, occ, spMap, spKey) {
      const cand = cleanFracVec(rawPos, 1e-5);
      if (!isDup(cand, spKey)) {
        if (expFracs.length >= MAX_CLIENT_ATOMS) {
          throw new Error("Expanded CIF exceeds client atom limit (" + MAX_CLIENT_ATOMS + ").");
        }
        expFracs.push(cand);
        if (!byKeyFrac.has(spKey)) byKeyFrac.set(spKey, []);
        byKeyFrac.get(spKey).push(cand);
        expSyms.push(sym);
        expLbls.push(lbl);
        expOccs.push(occ);
        expSp.push({ ...spMap });
      }
    }

    for (let i = 0; i < fracSites.length; i++) {
      const spKey = speciesMapKey(spIn[i]);
      pushIfUnique(fracSites[i], siteSymbols[i], siteLabels[i], occsIn[i], spIn[i], spKey);
    }
    for (let i = 0; i < fracSites.length; i++) {
      const spKey = speciesMapKey(spIn[i]);
      for (const op of parsedOps) {
        const cand = vecAdd3(matVec3(op.rot, fracSites[i]), op.trans);
        pushIfUnique(cand, siteSymbols[i], siteLabels[i], occsIn[i], spIn[i], spKey);
      }
    }
    return {
      fracs: expFracs,
      syms: expSyms,
      labels: expLbls,
      occs: siteOccs ? expOccs : null,
      species: siteSpecies ? expSp : null
    };
  }

  function minNewCifSiteDistance(expFracs, nInput, cell) {
    const nTot = expFracs.length;
    if (nTot <= 1 || nTot <= nInput) return Infinity;
    const metric = preparePeriodicMetric(cell, [true, true, true]);
    const rawDiffs = [];
    for (let k = nInput; k < nTot; k++) {
      for (let j = 0; j < nTot; j++) {
        if (k === j) continue;
        rawDiffs.push(vecMat3(vecSub3(expFracs[k], expFracs[j]), cell));
      }
    }
    if (rawDiffs.length === 0) return Infinity;
    const mic = evalBatchMIC(rawDiffs, metric);
    let minD = Infinity;
    for (const v of mic) {
      const d = norm3(v);
      if (d < minD) minD = d;
    }
    return minD;
  }

  function parseCIFJS(arg1, arg2, arg3) {
    const { filename, text, opts } = unpackParserArgs(arg1, arg2, arg3);
    const sgTable = resolveSpaceGroupTable(
      opts.sgTable || opts.spacegroupsTable || opts.spacegroups_table || opts
    );
    const tokens = tokenizeCifJS(text);
    const blocks = splitCifDataBlocks(tokens);
    const structBlocks = [];
    for (const [bName, bToks] of blocks) {
      const parsed = extractCifLoopsAndScalars(bToks);
      if (parsed.loops.some(([hdrs]) => hdrs.includes("_atom_site_fract_x"))) {
        structBlocks.push([bName, parsed]);
      }
    }
    if (structBlocks.length === 0) {
      throw new Error("No _atom_site_fract_* records found in CIF.");
    }

    let chosen = structBlocks[0];
    if (opts.block !== undefined && opts.block !== null) {
      if (typeof opts.block === "number") {
        if (opts.block < 0 || opts.block >= structBlocks.length) {
          throw new Error("CIF block index out of range: " + opts.block);
        }
        chosen = structBlocks[opts.block];
      } else {
        const key = String(opts.block).trim().replace(/^data_/i, "").toLowerCase();
        const found = structBlocks.find(([bn]) => bn.toLowerCase() === key);
        if (!found) throw new Error("CIF data block not found: " + opts.block);
        chosen = found;
      }
    }

    const [blockName, { scalars, loops }] = chosen;
    if (!scalars["_cell_length_a"] || !scalars["_cell_length_b"] || !scalars["_cell_length_c"]) {
      throw new Error("Missing _cell_length_a/b/c tags in CIF.");
    }
    const cell = cellparToCell(
      stripCifUncertainty(scalars["_cell_length_a"]),
      stripCifUncertainty(scalars["_cell_length_b"]),
      stripCifUncertainty(scalars["_cell_length_c"]),
      stripCifUncertainty(scalars["_cell_angle_alpha"] || "90"),
      stripCifUncertainty(scalars["_cell_angle_beta"] || "90"),
      stripCifUncertainty(scalars["_cell_angle_gamma"] || "90")
    );

    const symops = [];
    const fracList = [];
    const syms = [];
    const labels = [];
    const occs = [];
    let hasOcc = false;

    for (const [headers, rows] of loops) {
      for (const symTag of ["_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz"]) {
        const colIdx = headers.indexOf(symTag);
        if (colIdx >= 0) {
          for (const row of rows) symops.push(row[colIdx]);
        }
      }
      const ix = headers.indexOf("_atom_site_fract_x");
      const iy = headers.indexOf("_atom_site_fract_y");
      const iz = headers.indexOf("_atom_site_fract_z");
      if (ix < 0 || iy < 0 || iz < 0) continue;
      const it = headers.indexOf("_atom_site_type_symbol");
      const il = headers.indexOf("_atom_site_label");
      const ioOcc = headers.indexOf("_atom_site_occupancy");
      if (ioOcc >= 0) hasOcc = true;

      for (const row of rows) {
        const rawSym = it >= 0 ? row[it] : row[il >= 0 ? il : 0];
        syms.push(cleanCifElementSymbol(rawSym));
        labels.push(il >= 0 ? row[il] : rawSym);
        if (ioOcc >= 0) {
          const cleanOcc = row[ioOcc].trim();
          occs.push((cleanOcc === "?" || cleanOcc === ".") ? 1.0 : stripCifUncertainty(cleanOcc));
        } else {
          occs.push(1.0);
        }
        fracList.push([
          stripCifUncertainty(row[ix]),
          stripCifUncertainty(row[iy]),
          stripCifUncertainty(row[iz])
        ]);
      }
    }

    const rawOccs = hasOcc ? occs : null;
    const mergedIn = mergeCooccupiedCifSites(fracList, syms, labels, rawOccs, cell, null);
    const explicitOps = symops.map((s) => parseSymopStringJS(s)).filter(Boolean);

    let expanded;
    if (explicitOps.length > 0) {
      expanded = applyCifSymops(
        mergedIn.fracs,
        mergedIn.syms,
        mergedIn.labels,
        explicitOps,
        cell,
        mergedIn.occs,
        mergedIn.species
      );
    } else {
      const sgName = (
        scalars["_space_group_name_h-m_alt"] ||
        scalars["_symmetry_space_group_name_h-m"] ||
        ""
      ).trim();
      const rawNum = (
        scalars["_space_group_it_number"] ||
        scalars["_symmetry_int_tables_number"] ||
        ""
      ).trim();
      const sgNum = /^\d+$/.test(rawNum) ? parseInt(rawNum, 10) : null;

      if ((!sgNum && !sgName) || sgNum === 1 || normalizeHmSymbolJS(sgName) === "p1") {
        expanded = mergedIn;
      } else {
        const candidates = lookupSpacegroupCandidatesJS(sgName, sgNum, sgTable);
        if (candidates.length === 0) {
          expanded = mergedIn;
        } else {
          const evaluated = [];
          let trivialHit = null;
          for (const candOps of candidates) {
            const exp = applyCifSymops(
              mergedIn.fracs,
              mergedIn.syms,
              mergedIn.labels,
              candOps,
              cell,
              mergedIn.occs,
              mergedIn.species
            );
            if (exp.fracs.length === mergedIn.fracs.length) {
              trivialHit = exp;
              break;
            }
            const dMin = minNewCifSiteDistance(exp.fracs, mergedIn.fracs.length, cell);
            evaluated.push({ dMin, exp });
          }
          if (trivialHit) {
            expanded = trivialHit;
          } else {
            const valid = evaluated.filter((e) => e.dMin >= 0.85);
            if (valid.length > 0) {
              valid.sort((a, b) => a.exp.fracs.length - b.exp.fracs.length);
              expanded = valid[0].exp;
            } else {
              evaluated.sort((a, b) => b.dMin - a.dMin);
              expanded = evaluated[0].dMin >= 0.75 ? evaluated[0].exp : mergedIn;
            }
          }
        }
      }
    }

    const finalMerged = mergeCooccupiedCifSites(
      expanded.fracs,
      expanded.syms,
      expanded.labels,
      expanded.occs,
      cell,
      expanded.species
    );
    const isDisordered = finalMerged.species.some(
      (sp, idx) => Object.keys(sp).length > 1 || Math.abs(finalMerged.occs[idx] - 1.0) > 1e-6
    );
    const sgLabel =
      scalars["_space_group_name_h-m_alt"] ||
      scalars["_symmetry_space_group_name_h-m"] ||
      "";

    return normalizeStructureJS({
      name: filename || blockName || formatFormulaJS(finalMerged.syms) || "crystal",
      symbols: finalMerged.syms,
      positions: finalMerged.fracs.map((f) => vecMat3(f, cell)),
      cell,
      pbc: [true, true, true],
      atom_labels: finalMerged.labels,
      occupancies: (rawOccs !== null || isDisordered) ? finalMerged.occs : null,
      site_species: isDisordered ? finalMerged.species : null,
      metadata: {
        source: filename || blockName || "uploaded.cif",
        space_group: sgLabel,
        data_block: blockName
      }
    });
  }

  function parseSelectiveFlag(tok) {
    const norm = String(tok || "").trim().toUpperCase();
    if (norm === "T" || norm === "TRUE" || norm === ".TRUE.") return true;
    if (norm === "F" || norm === "FALSE" || norm === ".FALSE.") return false;
    throw new Error("Invalid Selective dynamics flag: " + tok);
  }

  function parsePOSCARJS(arg1, arg2, arg3) {
    const { filename, text } = unpackParserArgs(arg1, arg2, arg3);
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    if (lines.length < 8) {
      throw new Error("VASP POSCAR header is too short.");
    }
    const comment = lines[0].trim();
    const scaleTokens = lines[1].trim().split(/\s+/).filter(Boolean).map(Number);
    if (
      scaleTokens.length === 0 ||
      scaleTokens.some((v) => !Number.isFinite(v) || Math.abs(v) < 1e-12)
    ) {
      throw new Error("VASP POSCAR scaling factor cannot be zero.");
    }
    const rawCell = [2, 3, 4].map((k) => {
      const parts = lines[k].trim().split(/\s+/).slice(0, 3).map(Number);
      if (parts.length < 3 || parts.some((v) => !Number.isFinite(v))) {
        throw new Error("Invalid VASP POSCAR lattice vector on line " + (k + 1));
      }
      return parts;
    });
    const rawVol = Math.abs(det3x3(rawCell));
    if (rawVol < 1e-12) {
      throw new Error("VASP POSCAR lattice matrix has zero determinant.");
    }

    let scaleVec;
    let cell;
    if (scaleTokens.length >= 3) {
      if (scaleTokens[0] <= 0.0 || scaleTokens[1] <= 0.0 || scaleTokens[2] <= 0.0) {
        throw new Error("VASP 3-component scaling factors must all be positive.");
      }
      scaleVec = [scaleTokens[0], scaleTokens[1], scaleTokens[2]];
      cell = rawCell.map((row) => [row[0] * scaleVec[0], row[1] * scaleVec[1], row[2] * scaleVec[2]]);
    } else {
      const sVal = scaleTokens[0];
      const factor = sVal < 0.0 ? Math.cbrt(-sVal / rawVol) : sVal;
      scaleVec = [factor, factor, factor];
      cell = rawCell.map((row) => [row[0] * factor, row[1] * factor, row[2] * factor]);
    }

    const tokens5 = lines[5].trim().split(/\s+/).filter(Boolean);
    let species;
    let counts;
    let idx;
    if (tokens5.length > 0 && tokens5.every((tok) => /^[+-]?\d+$/.test(tok))) {
      counts = tokens5.map((t) => parseInt(t, 10));
      species = comment.split(/\s+/).filter(Boolean).slice(0, counts.length);
      if (species.length !== counts.length) {
        throw new Error("VASP 4 POSCAR lacks species symbols line; use VASP 5 format.");
      }
      idx = 6;
    } else {
      species = tokens5;
      counts = lines[6].trim().split(/\s+/).filter(Boolean).map((t) => parseInt(t, 10));
      idx = 7;
    }

    if (
      species.length !== counts.length ||
      counts.some((c) => !Number.isInteger(c) || c < 0)
    ) {
      throw new Error("Mismatch or negative VASP atom counts.");
    }
    const nTotal = counts.reduce((a, b) => a + b, 0);
    if (nTotal <= 0) throw new Error("VASP POSCAR contains zero atoms.");
    if (nTotal > MAX_CLIENT_ATOMS) {
      throw new Error("VASP POSCAR exceeds client atom limit.");
    }

    const symbols = [];
    for (let i = 0; i < species.length; i++) {
      const canon = canonicalElementSymbol(species[i]);
      for (let c = 0; c < counts[i]; c++) symbols.push(canon);
    }

    if (idx >= lines.length) throw new Error("Truncated VASP coordinate mode line.");
    const hasSelective = lines[idx].trim().toLowerCase().startsWith("s");
    if (hasSelective) idx++;
    if (idx >= lines.length) throw new Error("Truncated VASP coordinate mode line.");
    const mode = lines[idx].trim().toLowerCase();
    const isCartesian = mode.startsWith("c") || mode.startsWith("k");
    const startRow = idx + 1;
    if (startRow + nTotal > lines.length) {
      throw new Error("Truncated POSCAR coordinate block.");
    }

    const positions = new Array(nTotal);
    const selArr = hasSelective ? new Array(nTotal) : null;
    for (let k = 0; k < nTotal; k++) {
      const parts = lines[startRow + k].trim().split(/\s+/).filter(Boolean);
      if (parts.length < 3) {
        throw new Error("Malformed POSCAR coordinate line " + (startRow + k + 1));
      }
      const c0 = Number(parts[0]);
      const c1 = Number(parts[1]);
      const c2 = Number(parts[2]);
      if (!Number.isFinite(c0) || !Number.isFinite(c1) || !Number.isFinite(c2)) {
        throw new Error("Non-finite POSCAR coordinate on line " + (startRow + k + 1));
      }
      if (selArr) {
        if (parts.length < 6) {
          throw new Error("Missing Selective dynamics T/F flags at line " + (startRow + k + 1));
        }
        selArr[k] = [
          parseSelectiveFlag(parts[3]),
          parseSelectiveFlag(parts[4]),
          parseSelectiveFlag(parts[5])
        ];
      }
      positions[k] = isCartesian
        ? [c0 * scaleVec[0], c1 * scaleVec[1], c2 * scaleVec[2]]
        : vecMat3([c0, c1, c2], cell);
    }

    return normalizeStructureJS({
      name: filename || comment || formatFormulaJS(symbols) || "POSCAR",
      symbols,
      positions,
      cell,
      pbc: [true, true, true],
      selective_dynamics: selArr,
      metadata: {
        comment,
        source: filename || "POSCAR"
      }
    });
  }

  function parseExtxyzComment(comment) {
    const meta = { comment };
    const rx = /(\w+)=(?:"([^"]*)"|(\S+))/g;
    let m;
    while ((m = rx.exec(comment)) !== null) {
      meta[m[1]] = m[2] !== undefined ? m[2] : m[3];
    }
    return meta;
  }

  function parseExtxyzPbc(rawPbc) {
    const cleaned = String(rawPbc || "").replace(/,/g, " ").trim();
    let flags = cleaned.split(/\s+/).filter(Boolean);
    if (flags.length === 1 && flags[0].length === 3) {
      flags = [flags[0][0], flags[0][1], flags[0][2]];
    }
    if (flags.length !== 3) return null;
    return [
      /^(T|TRUE|1)$/i.test(flags[0]),
      /^(T|TRUE|1)$/i.test(flags[1]),
      /^(T|TRUE|1)$/i.test(flags[2])
    ];
  }

  function parseExtxyzPropertiesSpec(rawSpec) {
    const tokens = String(rawSpec || "").trim().split(":");
    if (tokens.length < 3 || tokens.length % 3 !== 0) {
      throw new Error("Malformed extXYZ Properties specification: " + rawSpec);
    }
    const specs = [];
    for (let i = 0; i < tokens.length; i += 3) {
      const name = tokens[i].trim().toLowerCase();
      const dtype = tokens[i + 1].trim().toUpperCase();
      const width = parseInt(tokens[i + 2].trim(), 10);
      if (!["S", "R", "I", "L"].includes(dtype) || !Number.isInteger(width) || width <= 0) {
        throw new Error("Invalid extXYZ field spec: " + name + ":" + dtype + ":" + tokens[i + 2]);
      }
      specs.push([name, dtype, width]);
    }
    return specs;
  }

  function tokenizeXyzRow(line) {
    if (!line.includes('"') && !line.includes("'")) {
      return line.trim().split(/\s+/).filter(Boolean);
    }
    const out = [];
    let i = 0;
    const n = line.length;
    while (i < n) {
      while (i < n && /\s/.test(line[i])) i++;
      if (i >= n) break;
      const ch = line[i];
      if (ch === '"' || ch === "'") {
        const q = ch;
        i++;
        let buf = "";
        let closed = false;
        while (i < n) {
          if (line[i] === "\\" && q === '"' && i + 1 < n) {
            buf += line[i + 1];
            i += 2;
          } else if (line[i] === q) {
            closed = true;
            i++;
            break;
          } else {
            buf += line[i++];
          }
        }
        if (!closed) throw new Error("Unclosed quote in extXYZ atom row: " + line);
        out.push(buf);
      } else {
        const start = i;
        while (i < n && !/\s/.test(line[i])) i++;
        out.push(line.slice(start, i));
      }
    }
    return out;
  }

  function parseExtxyzBool(tok, dtypeCode) {
    if (dtypeCode === "I") {
      const iv = parseInt(tok, 10);
      if (!Number.isInteger(iv)) throw new Error("Invalid extXYZ integer mask token: " + tok);
      return iv !== 0;
    }
    const up = String(tok || "").trim().toUpperCase();
    if (up === "T" || up === "TRUE" || up === "1") return true;
    if (up === "F" || up === "FALSE" || up === "0") return false;
    throw new Error("Invalid extXYZ logical token: " + tok);
  }

  function parseSingleXyzFrame(lines, start, filename) {
    let cur = start;
    while (cur < lines.length && !lines[cur].trim()) cur++;
    if (cur >= lines.length) return null;

    const countTok = lines[cur].trim().split(/\s+/)[0];
    if (!/^[+-]?\d+$/.test(countTok)) {
      throw new Error("Invalid XYZ atom count at line " + (cur + 1) + ": " + lines[cur]);
    }
    const nAtoms = parseInt(countTok, 10);
    if (nAtoms < 0) throw new Error("Negative XYZ atom count: " + nAtoms);
    if (nAtoms > MAX_CLIENT_ATOMS) throw new Error("XYZ frame exceeds client atom limit.");
    if (cur + 1 + nAtoms >= lines.length) {
      throw new Error("Truncated XYZ frame before all atoms read.");
    }

    const comment = lines[cur + 1].trim();
    const meta = parseExtxyzComment(comment);
    let cell = null;
    let pbc = [false, false, false];
    if (meta.Lattice !== undefined || meta.lattice !== undefined) {
      const latRaw = String(meta.Lattice !== undefined ? meta.Lattice : meta.lattice);
      const nums = latRaw.trim().split(/\s+/).filter(Boolean).map(Number);
      if (nums.length !== 9 || nums.some((v) => !Number.isFinite(v))) {
        throw new Error("extXYZ Lattice requires 9 finite floats.");
      }
      cell = [nums.slice(0, 3), nums.slice(3, 6), nums.slice(6, 9)];
      pbc = [true, true, true];
    }
    if (meta.pbc !== undefined || meta.PBC !== undefined) {
      const parsedPbc = parseExtxyzPbc(meta.pbc !== undefined ? meta.pbc : meta.PBC);
      if (parsedPbc) pbc = parsedPbc;
    }

    const rawProps = meta.Properties !== undefined ? meta.Properties : meta.properties;
    const propSpecs = rawProps !== undefined
      ? parseExtxyzPropertiesSpec(rawProps)
      : [["species", "S", 1], ["pos", "R", 3]];

    const totalCols = propSpecs.reduce((s, sp) => s + sp[2], 0);
    const rowsTokens = new Array(nAtoms);
    for (let i = 0; i < nAtoms; i++) {
      const parts = tokenizeXyzRow(lines[cur + 2 + i]);
      if (parts.length < totalCols) {
        throw new Error(
          "Malformed XYZ atom line at " + (cur + 3 + i) +
          ": expected >= " + totalCols + " columns, got " + parts.length
        );
      }
      rowsTokens[i] = parts;
    }

    const arrays = {};
    let col0 = 0;
    for (const [name, dtype, width] of propSpecs) {
      if (["species", "element", "symbol", "z", "numbers"].includes(name) && width === 1) {
        arrays.symbols = rowsTokens.map((r) => canonicalElementSymbol(r[col0]));
      } else if ((name === "pos" || name === "positions") && width === 3) {
        arrays.positions = rowsTokens.map((r) => {
          const v = [Number(r[col0]), Number(r[col0 + 1]), Number(r[col0 + 2])];
          if (v.some((x) => !Number.isFinite(x))) throw new Error("Non-finite XYZ position.");
          return v;
        });
      } else if ((name === "forces" || name === "force") && width === 3) {
        arrays.forces = rowsTokens.map((r) => [Number(r[col0]), Number(r[col0 + 1]), Number(r[col0 + 2])]);
      } else if (["vel", "velo", "velocities"].includes(name) && width === 3) {
        arrays.velocities = rowsTokens.map((r) => [Number(r[col0]), Number(r[col0 + 1]), Number(r[col0 + 2])]);
      } else if (["charge", "charges", "initial_charges"].includes(name) && width === 1) {
        arrays.charges = rowsTokens.map((r) => Number(r[col0]));
      } else if (
        ["magmom", "magmoms", "initial_magmoms", "magnetic_moments"].includes(name) &&
        (width === 1 || width === 3)
      ) {
        arrays.magnetic_moments = width === 1
          ? rowsTokens.map((r) => Number(r[col0]))
          : rowsTokens.map((r) => [Number(r[col0]), Number(r[col0 + 1]), Number(r[col0 + 2])]);
      } else if ((name === "occupancy" || name === "occupancies") && width === 1) {
        arrays.occupancies = rowsTokens.map((r) => Number(r[col0]));
      } else if ((name === "site_id" || name === "site_ids") && width === 1) {
        arrays.site_ids = rowsTokens.map((r) => parseInt(r[col0], 10));
      } else if (
        (name === "move_mask" || name === "selective_dynamics") &&
        width === 3 &&
        (dtype === "L" || dtype === "I")
      ) {
        arrays.selective_dynamics = rowsTokens.map((r) => [
          parseExtxyzBool(r[col0], dtype),
          parseExtxyzBool(r[col0 + 1], dtype),
          parseExtxyzBool(r[col0 + 2], dtype)
        ]);
      } else if (["label", "labels", "atom_label", "atom_labels"].includes(name) && width === 1) {
        arrays.atom_labels = rowsTokens.map((r) => r[col0]);
      }
      col0 += width;
    }

    if (!arrays.symbols || !arrays.positions) {
      throw new Error("extXYZ Properties must define both species and 3D pos columns.");
    }

    const energies = {};
    for (const ekey of ["energy", "Energy", "free_energy"]) {
      if (meta[ekey] !== undefined && Number.isFinite(Number(meta[ekey]))) {
        energies.total = Number(meta[ekey]);
        break;
      }
    }
    if (energies.total === undefined) {
      const em = comment.match(/(?<![A-Za-z0-9_])energy\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/);
      if (em && Number.isFinite(Number(em[1]))) energies.total = Number(em[1]);
    }
    for (const [k, v] of Object.entries(meta)) {
      if (k.startsWith("energy_") && k.length > 7 && Number.isFinite(Number(v))) {
        energies[k.slice(7)] = Number(v);
      }
    }

    if (filename) meta.source = filename;
    const struct = normalizeStructureJS({
      name: filename || formatFormulaJS(arrays.symbols) || "XYZ",
      symbols: arrays.symbols,
      positions: arrays.positions,
      cell,
      pbc,
      charges: arrays.charges || null,
      velocities: arrays.velocities || null,
      forces: arrays.forces || null,
      energies,
      atom_labels: arrays.atom_labels || null,
      occupancies: arrays.occupancies || null,
      magnetic_moments: arrays.magnetic_moments || null,
      site_ids: arrays.site_ids || null,
      selective_dynamics: arrays.selective_dynamics || null,
      metadata: meta
    });
    return { frame: struct, nextIdx: cur + 2 + nAtoms };
  }

  function parseXYZJS(arg1, arg2, arg3) {
    const { filename, text, opts } = unpackParserArgs(arg1, arg2, arg3);
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    const frames = [];
    let cursor = 0;
    const parseAll = opts.allFrames !== false;
    while (cursor < lines.length) {
      const res = parseSingleXyzFrame(lines, cursor, filename);
      if (!res) break;
      frames.push(res.frame);
      cursor = res.nextIdx;
      if (!parseAll && opts.frameIndex === undefined) break;
    }
    if (frames.length === 0) {
      throw new Error("No XYZ frames found.");
    }
    if (opts.returnFrames === true) return frames;
    const targetIdx = opts.frameIndex !== undefined ? Number(opts.frameIndex) : 0;
    if (targetIdx < 0 || targetIdx >= frames.length) {
      throw new Error("Requested XYZ frameIndex " + targetIdx + " out of range.");
    }
    const lead = { ...frames[targetIdx] };
    if (frames.length > 1) {
      lead.frames = frames;
    }
    return lead;
  }

  function extractPdbElement(line) {
    const rawElem = line.length >= 78 ? line.slice(76, 78).trim() : "";
    if (rawElem) return canonicalElementSymbol(rawElem);
    const atomField = line.length >= 16 ? line.slice(12, 16) : line.slice(12);
    if (
      atomField.length >= 2 &&
      /[A-Za-z]/.test(atomField[0]) &&
      /[A-Za-z]/.test(atomField[1]) &&
      atomField[0].toUpperCase() !== "H" &&
      atomField[0].toUpperCase() !== "D"
    ) {
      const cand2 = atomField[0].toUpperCase() + atomField[1].toLowerCase();
      if (SYMBOL_TO_Z[cand2]) return cand2;
    }
    const cleaned = atomField.trim().replace(/[^A-Za-z]/g, "");
    if (cleaned) return canonicalElementSymbol(cleaned[0].toUpperCase());
    throw new Error("Cannot infer PDB element symbol from line: " + line);
  }

  function parsePDBJS(arg1, arg2, arg3) {
    const { filename, text, opts } = unpackParserArgs(arg1, arg2, arg3);
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    let cell = null;
    let pbc = [false, false, false];
    const syms = [];
    const coords = [];
    const labels = [];
    const occs = [];
    let hasOccColumn = false;
    const serialToIdx = new Map();
    const dirCounts = new Map();
    let inFirstModel = true;

    for (const line of lines) {
      const rec = line.slice(0, 6).trim();
      if (rec === "CRYST1" && line.length >= 54) {
        const a = parseFloat(line.slice(6, 15));
        const b = parseFloat(line.slice(15, 24));
        const c = parseFloat(line.slice(24, 33));
        const al = parseFloat(line.slice(33, 40)) || 90.0;
        const be = parseFloat(line.slice(40, 47)) || 90.0;
        const ga = parseFloat(line.slice(47, 54)) || 90.0;
        if (a > 0 && b > 0 && c > 0) {
          cell = cellparToCell(a, b, c, al, be, ga);
          pbc = [true, true, true];
        }
      } else if (rec === "ENDMDL") {
        if (syms.length > 0) inFirstModel = false;
      } else if (inFirstModel && (rec === "ATOM" || rec === "HETATM") && line.length >= 54) {
        const altLoc = line.length > 16 ? line[16] : " ";
        if (altLoc !== " " && altLoc !== "A" && altLoc !== "1") continue;
        const x = parseFloat(line.slice(30, 38));
        const y = parseFloat(line.slice(38, 46));
        const z = parseFloat(line.slice(46, 54));
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
        const idx = syms.length;
        const ser = parseInt(line.slice(6, 11).trim(), 10);
        if (Number.isInteger(ser)) serialToIdx.set(ser, idx);
        syms.push(extractPdbElement(line));
        coords.push([x, y, z]);
        labels.push(line.slice(12, 16).trim());
        const occSlice = line.length >= 60 ? line.slice(54, 60).trim() : "";
        if (occSlice) {
          const ov = parseFloat(occSlice);
          if (Number.isFinite(ov) && ov >= 0.0 && ov <= 1.0 + 1e-3) {
            occs.push(Math.min(1.0, ov));
            hasOccColumn = true;
          } else {
            occs.push(1.0);
          }
        } else {
          occs.push(1.0);
        }
      } else if (rec === "CONECT" && line.length >= 11) {
        const fields = [];
        for (let off = 6; off < Math.min(line.length, 31); off += 5) {
          const slot = line.slice(off, Math.min(line.length, off + 5)).trim();
          if (slot && /^-?\d+$/.test(slot)) fields.push(parseInt(slot, 10));
        }
        if (fields.length >= 2 && serialToIdx.has(fields[0])) {
          const u = serialToIdx.get(fields[0]);
          for (let k = 1; k < fields.length; k++) {
            if (!serialToIdx.has(fields[k])) continue;
            const v = serialToIdx.get(fields[k]);
            if (u === v) continue;
            const dKey = u + ":" + v;
            dirCounts.set(dKey, (dirCounts.get(dKey) || 0) + 1);
          }
        }
      }
    }

    if (syms.length === 0) {
      throw new Error("No ATOM/HETATM records found in PDB.");
    }

    let bonds = [];
    const seenPairs = new Set();
    const sortedKeys = Array.from(dirCounts.keys());
    for (const key of sortedKeys) {
      const [uStr, vStr] = key.split(":");
      const u = Number(uStr);
      const v = Number(vStr);
      const i = Math.min(u, v);
      const j = Math.max(u, v);
      const pKey = i + ":" + j;
      if (seenPairs.has(pKey)) continue;
      seenPairs.add(pKey);
      const mult = Math.max(dirCounts.get(i + ":" + j) || 0, dirCounts.get(j + ":" + i) || 0);
      bonds.push(makeBondRecord(i, j, Math.min(3.0, Math.max(1.0, mult)), [0, 0, 0]));
    }
    bonds.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
    if (bonds.length > 0) {
      bonds = inferBondOrdersJS(syms, coords, bonds);
    }

    if (opts.guardDummyBox !== false && isDummyBoxMoleculeJS(syms, coords, cell, pbc, bonds, opts)) {
      cell = null;
      pbc = [false, false, false];
    }

    return normalizeStructureJS({
      name: filename || formatFormulaJS(syms) || "PDB",
      symbols: syms,
      positions: coords,
      cell,
      pbc,
      bonds,
      atom_labels: labels,
      occupancies: hasOccColumn ? occs : null,
      metadata: { source: filename || "uploaded.pdb" }
    });
  }

  function parseSDFJS(arg1, arg2, arg3) {
    const { filename, text } = unpackParserArgs(arg1, arg2, arg3);
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    if (lines.length < 5) throw new Error("Truncated SDF/MOL header.");
    const cLine = lines[3];
    const nAtoms = parseInt(cLine.slice(0, 3).trim(), 10);
    const nBonds = parseInt(cLine.slice(3, 6).trim(), 10);
    if (!Number.isInteger(nAtoms) || nAtoms < 0 || lines.length < 4 + nAtoms + nBonds) {
      throw new Error("Malformed V2000 SDF/MOL counts line.");
    }
    const syms = [];
    const pos = [];
    const bonds = [];
    for (let i = 0; i < nAtoms; i++) {
      const l = lines[4 + i];
      pos.push([parseFloat(l.slice(0, 10)), parseFloat(l.slice(10, 20)), parseFloat(l.slice(20, 30))]);
      syms.push(canonicalElementSymbol(l.slice(31, 34).trim()));
    }
    for (let b = 0; b < nBonds; b++) {
      const l = lines[4 + nAtoms + b];
      const i = parseInt(l.slice(0, 3).trim(), 10) - 1;
      const j = parseInt(l.slice(3, 6).trim(), 10) - 1;
      const bType = parseInt(l.slice(6, 9).trim(), 10) || 1;
      const order = bType === 4 ? 1.5 : Number(bType);
      bonds.push(makeBondRecord(i, j, order, [0, 0, 0]));
    }
    return normalizeStructureJS({
      name: filename || lines[0].trim() || formatFormulaJS(syms) || "SDF",
      symbols: syms,
      positions: pos,
      cell: null,
      pbc: [false, false, false],
      bonds,
      metadata: { source: filename || "uploaded.sdf", comment: lines[0].trim() }
    });
  }

  function parseCUBEJS(arg1, arg2, arg3) {
    const { filename, text } = unpackParserArgs(arg1, arg2, arg3);
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    if (lines.length < 7) throw new Error("Truncated Gaussian CUBE file.");
    const line3 = lines[2].trim().split(/\s+/);
    const nRaw = parseInt(line3[0], 10);
    const nAtoms = Math.abs(nRaw);
    if (!Number.isInteger(nAtoms) || lines.length < 6 + nAtoms) {
      throw new Error("Malformed Gaussian CUBE atom header.");
    }
    const syms = [];
    const pos = [];
    for (let k = 0; k < nAtoms; k++) {
      const parts = lines[6 + k].trim().split(/\s+/);
      const z = parseInt(parts[0], 10);
      syms.push(canonicalElementSymbol(z));
      pos.push([
        Number(parts[2]) * BOHR_TO_ANGSTROM,
        Number(parts[3]) * BOHR_TO_ANGSTROM,
        Number(parts[4]) * BOHR_TO_ANGSTROM
      ]);
    }
    return normalizeStructureJS({
      name: filename || lines[0].trim() || formatFormulaJS(syms) || "CUBE",
      symbols: syms,
      positions: pos,
      cell: null,
      pbc: [false, false, false],
      metadata: { source: filename || "uploaded.cube", comment: lines[0].trim() }
    });
  }

  function parseJSONStructureJS(filename, text) {
    const parsed = JSON.parse(text);
    if (parsed && parsed.current && Array.isArray(parsed.current.symbols)) {
      return normalizeStructureJS({ name: filename || parsed.current.name, ...parsed.current });
    }
    if (parsed && Array.isArray(parsed.symbols) && Array.isArray(parsed.positions)) {
      return normalizeStructureJS({ name: filename || parsed.name, ...parsed });
    }
    throw new Error("Unrecognized structure/session JSON schema in " + (filename || "JSON"));
  }

  function parseStructureTextJS(filename, text, tables) {
    const fname = String(filename || "").trim();
    const base = fname.split(/[\\/]/).pop() || "";
    const low = base.toLowerCase();
    const up = base.toUpperCase();
    const opts = { ...(tables || {}), filename: base };

    if (low.endsWith(".cif")) return parseCIFJS(base, text, opts);
    if (
      low.endsWith(".poscar") ||
      low.endsWith(".contcar") ||
      low.endsWith(".vasp") ||
      up === "POSCAR" ||
      up === "CONTCAR" ||
      up.startsWith("POSCAR") ||
      up.startsWith("CONTCAR")
    ) {
      return parsePOSCARJS(base, text, opts);
    }
    if (low.endsWith(".xyz") || low.endsWith(".extxyz")) {
      return parseXYZJS(base, text, opts);
    }
    if (low.endsWith(".pdb") || low.endsWith(".ent")) {
      return parsePDBJS(base, text, opts);
    }
    if (low.endsWith(".sdf") || low.endsWith(".mol")) {
      return parseSDFJS(base, text, opts);
    }
    if (low.endsWith(".cube") || low.endsWith(".cub")) {
      return parseCUBEJS(base, text, opts);
    }
    if (low.endsWith(".json")) {
      return parseJSONStructureJS(base, text);
    }

    // Content-based auto-detection fallback
    const trimmed = String(text || "").trim();
    if (trimmed.startsWith("{")) return parseJSONStructureJS(base, trimmed);
    if (/_cell_length_a/i.test(trimmed) || /_atom_site_fract_x/i.test(trimmed)) {
      return parseCIFJS(base || "structure.cif", text, opts);
    }
    if (/^(CRYST1|ATOM  |HETATM)/m.test(trimmed)) {
      return parsePDBJS(base || "structure.pdb", text, opts);
    }
    if (/V2000/.test(trimmed)) {
      return parseSDFJS(base || "structure.sdf", text, opts);
    }
    const firstLine = trimmed.split(/\r?\n/)[0].trim();
    if (/^\d+$/.test(firstLine)) {
      return parseXYZJS(base || "structure.xyz", text, opts);
    }
    const headLines = trimmed.split(/\r?\n/).slice(0, 9);
    if (headLines.length >= 8 && headLines.slice(5, 9).some((l) => /^(direct|cartesian|kartesian|selective)/i.test(l.trim()))) {
      return parsePOSCARJS(base || "POSCAR", text, opts);
    }
    throw new Error("Unsupported structure format for file: " + (fname || "<text>"));
  }

  /* ======================================================================
   * 8. Export Fidelity Diagnostics & Full-Fidelity Writers (CIF, POSCAR, XYZ/extXYZ)
   * ====================================================================== */

  function poscarSpeciesPermutationJS(symbols) {
    const grouped = new Map();
    for (let i = 0; i < symbols.length; i++) {
      const s = symbols[i];
      if (!grouped.has(s)) grouped.set(s, []);
      grouped.get(s).push(i);
    }
    const perm = [];
    for (const indices of grouped.values()) {
      for (const idx of indices) perm.push(idx);
    }
    return perm;
  }

  function normalizeExportFormatJS(targetFormat) {
    let norm = String(targetFormat || "").trim().toLowerCase().replace(/^\.+/, "");
    if (norm === "contcar") norm = "poscar";
    if (!SUPPORTED_EXPORT_FORMATS.has(norm)) {
      throw new Error(
        "Unsupported export format '" + targetFormat + "'. Supported: " +
        Array.from(SUPPORTED_EXPORT_FORMATS).sort().join(", ")
      );
    }
    return norm;
  }

  function assessExportFidelityJS(struct, targetFormat, opts) {
    const options = opts || {};
    const allowDisorder = Boolean(options.allowDisorder ?? options.allow_disorder ?? false);
    const normFmt = normalizeExportFormatJS(targetFormat);
    const norm = normalizeStructureJS(struct);
    const nAtoms = norm.symbols.length;

    const isSchematic = Boolean(norm.metadata && norm.metadata.representation_mode === "schematic");
    const disorder = hasPartialOccupancyJS(norm);
    const isVasp = normFmt === "poscar" || normFmt === "vasp";

    let canExport = true;
    let blockReason = null;
    const guardNotes = [];

    if (isSchematic && STRICT_ORDERED_FORMATS.has(normFmt)) {
      if (!allowDisorder) {
        canExport = false;
        blockReason =
          "Cannot export schematic defect structure (representation_mode='schematic') to '" +
          normFmt + "' as physical DFT/MD coordinates. Rebuild with mode='atomistic' or pass allowDisorder=true to override.";
      } else {
        guardNotes.push(
          "Schematic defect representation exported to '" + normFmt +
          "' with allowDisorder=true; coordinates are illustrative and non-physical for direct DFT/MD calculations."
        );
      }
    } else if (isSchematic && normFmt === "cif") {
      guardNotes.push("Schematic representation_mode metadata is not encoded in CIF.");
    }

    if (canExport && disorder && STRICT_ORDERED_FORMATS.has(normFmt) && !allowDisorder) {
      canExport = false;
      blockReason =
        "Structure contains partial occupancies or co-occupied site_species that '" +
        normFmt + "' cannot represent as explicit ordered atoms. Run realize_disordered_supercell(...) first, " +
        "export to 'cif', or pass allowDisorder=true to collapse sites to majority species.";
    }

    if (canExport && isVasp && !norm.cell) {
      canExport = false;
      blockReason = "POSCAR export requires a non-null unit cell.";
    }

    let reordered = false;
    let sitePerm = null;
    if (isVasp) {
      const perm = poscarSpeciesPermutationJS(norm.symbols);
      if (perm.some((idx, pos) => idx !== pos)) {
        reordered = true;
        sitePerm = perm;
      }
    }

    const preserved = ["symbols", "positions"];
    const dropped = [];
    const fieldWarnings = [];

    if (isSchematic) {
      dropped.push("representation_mode");
    }

    if (norm.cell) {
      if (normFmt === "xyz") {
        dropped.push("cell");
        fieldWarnings.push("Unit cell matrix dropped in plain XYZ export (use .extxyz, .cif, or POSCAR).");
      } else {
        preserved.push("cell");
      }
    } else if (isVasp) {
      fieldWarnings.push("POSCAR export requires a non-None unit cell.");
    }

    const hasNon3dPbc = Boolean(norm.cell && !(norm.pbc[0] && norm.pbc[1] && norm.pbc[2]));
    const anyPbc = Boolean(norm.pbc[0] || norm.pbc[1] || norm.pbc[2]);
    if (normFmt === "extxyz" || normFmt === "ase" || normFmt === "pymatgen") {
      if (norm.cell || anyPbc) preserved.push("pbc");
    } else if (normFmt === "xyz") {
      if (anyPbc) {
        dropped.push("pbc");
        fieldWarnings.push("Periodic boundary flags dropped in plain XYZ.");
      }
    } else if (hasNon3dPbc) {
      dropped.push("pbc");
      fieldWarnings.push(
        "Partial/non-3D periodicity cannot be encoded in " + normFmt.toUpperCase() +
        " (implicitly treated as 3D periodic)."
      );
    } else if (norm.cell) {
      preserved.push("pbc");
    }

    if (norm.bonds && norm.bonds.length > 0) {
      dropped.push("bonds");
      fieldWarnings.push(
        "Explicit chemical bonds (" + norm.bonds.length + ") dropped in " + normFmt.toUpperCase() + " export."
      );
    }

    const richFmts = new Set(["extxyz", "ase", "pymatgen"]);
    const arraySpecs = [
      ["charges", norm.charges !== null, richFmts, "Atomic charges"],
      ["velocities", norm.velocities !== null, richFmts, "Atomic velocities"],
      ["forces", norm.forces !== null, richFmts, "Atomic forces"],
      ["energies", Object.keys(norm.energies).length > 0, new Set(["extxyz", "ase"]), "Scalar energies"],
      ["atom_labels", norm.atom_labels !== null, new Set(["cif", "extxyz", "ase", "pymatgen"]), "Per-atom labels"],
      ["magnetic_moments", norm.magnetic_moments !== null, richFmts, "Magnetic moments"],
      [
        "selective_dynamics",
        norm.selective_dynamics !== null,
        new Set(["poscar", "vasp", "extxyz", "ase", "pymatgen"]),
        "Selective dynamics constraints"
      ]
    ];

    for (const [fName, isPresent, supSet, label] of arraySpecs) {
      if (!isPresent) continue;
      if (supSet.has(normFmt)) {
        preserved.push(fName);
      } else {
        dropped.push(fName);
        fieldWarnings.push(label + " dropped in " + normFmt.toUpperCase() + " export.");
      }
    }

    if (norm.occupancies !== null) {
      const hasPartial = norm.occupancies.some((o) => Math.abs(Number(o) - 1.0) > 1e-6);
      if (["cif", "extxyz", "ase", "pymatgen"].includes(normFmt)) {
        preserved.push("occupancies");
      } else if (hasPartial) {
        dropped.push("occupancies");
        fieldWarnings.push(
          "Partial site occupancies dropped in " + normFmt.toUpperCase() +
          " (sites written with unit occupancy)."
        );
      }
    }

    if (norm.site_species !== null) {
      const hasCoocc = norm.site_species.some((sp) => Object.keys(sp).length > 1);
      const hasVac = norm.site_species.some(
        (sp) => Object.values(sp).reduce((a, b) => a + Number(b), 0.0) < 1.0 - 1e-6
      );
      if (["cif", "ase", "pymatgen"].includes(normFmt)) {
        preserved.push("site_species");
      } else if (hasCoocc || (hasVac && ["poscar", "vasp", "xyz"].includes(normFmt))) {
        dropped.push("site_species");
        fieldWarnings.push(
          "Co-occupied site_species collapsed to majority element symbols in " +
          normFmt.toUpperCase() + " export."
        );
      }
    }

    if (norm.site_ids) {
      const isSequential = norm.site_ids.every((sid, idx) => sid === idx);
      if (["extxyz", "ase", "pymatgen"].includes(normFmt)) {
        preserved.push("site_ids");
      } else if (!isSequential || (reordered && nAtoms > 0)) {
        dropped.push("site_ids");
        fieldWarnings.push("Persistent site_ids lineage not preserved in " + normFmt.toUpperCase() + " export.");
      }
    }

    const warnings = [];
    if (blockReason) warnings.push(blockReason);
    warnings.push(...guardNotes);
    if (reordered) {
      warnings.push("POSCAR groups sites by chemical species, permuting atom indices.");
    }
    warnings.push(...fieldWarnings);

    const report = {
      canExport,
      blockReason,
      targetFormat: normFmt,
      preservedFields: preserved,
      droppedFields: dropped,
      reorderedSites: reordered,
      sitePermutation: sitePerm,
      hasUnresolvedDisorder: disorder,
      isSchematic,
      warnings
    };
    Object.defineProperties(report, {
      can_export: { value: canExport, enumerable: false },
      block_reason: { value: blockReason, enumerable: false },
      target_format: { value: normFmt, enumerable: false },
      preserved_fields: { value: preserved, enumerable: false },
      dropped_fields: { value: dropped, enumerable: false },
      reordered_sites: { value: reordered, enumerable: false },
      site_permutation: { value: sitePerm, enumerable: false },
      has_unresolved_disorder: { value: disorder, enumerable: false },
      is_schematic: { value: isSchematic, enumerable: false }
    });
    return report;
  }

  function quoteCifToken(val) {
    const cleaned = String(val || "").replace(/\n/g, " ").trim();
    if (!cleaned) return "''";
    if (/\s/.test(cleaned) || cleaned.startsWith("_") || cleaned.startsWith("#")) {
      return "'" + cleaned.replace(/'/g, "") + "'";
    }
    return cleaned;
  }

  function orderedSiteSpeciesEntries(spMap, primarySym) {
    return Object.entries(spMap).sort((a, b) => {
      const pa = a[0] === primarySym ? 0 : 1;
      const pb = b[0] === primarySym ? 0 : 1;
      if (pa !== pb) return pa - pb;
      if (b[1] !== a[1]) return b[1] - a[1];
      return a[0] < b[0] ? -1 : (a[0] > b[0] ? 1 : 0);
    });
  }

  function writeCIFJS(struct) {
    const norm = normalizeStructureJS(struct);
    const rawBlock = String(
      (norm.metadata && norm.metadata.data_block) || formatFormulaJS(norm) || "structure"
    );
    const blockName = rawBlock.trim().replace(/\s+/g, "_") || "structure";
    const lines = ["data_" + blockName];

    let effCell;
    let frac;
    if (norm.cell) {
      effCell = norm.cell;
      const inv = inv3x3(effCell);
      if (!inv) throw new Error("Unit cell matrix is singular (zero volume).");
      frac = norm.positions.map((p) => vecMat3(p, inv));
    } else {
      lines.push("# Synthetic non-periodic bounding box for aperiodic structure");
      let boxDiag = [12.0, 12.0, 12.0];
      if (norm.positions.length > 0) {
        const minC = [Infinity, Infinity, Infinity];
        const maxC = [-Infinity, -Infinity, -Infinity];
        for (const p of norm.positions) {
          for (let d = 0; d < 3; d++) {
            if (p[d] < minC[d]) minC[d] = p[d];
            if (p[d] > maxC[d]) maxC[d] = p[d];
          }
        }
        boxDiag = [
          Math.max(maxC[0] - minC[0] + 12.0, 10.0),
          Math.max(maxC[1] - minC[1] + 12.0, 10.0),
          Math.max(maxC[2] - minC[2] + 12.0, 10.0)
        ];
      }
      effCell = [
        [boxDiag[0], 0.0, 0.0],
        [0.0, boxDiag[1], 0.0],
        [0.0, 0.0, boxDiag[2]]
      ];
      frac = norm.positions.map((p) => [p[0] / boxDiag[0], p[1] / boxDiag[1], p[2] / boxDiag[2]]);
    }

    const [a, b, c, alpha, beta, gamma] = cellToCellpar(effCell);
    lines.push(
      "_cell_length_a                  " + a.toFixed(8),
      "_cell_length_b                  " + b.toFixed(8),
      "_cell_length_c                  " + c.toFixed(8),
      "_cell_angle_alpha               " + alpha.toFixed(8),
      "_cell_angle_beta                " + beta.toFixed(8),
      "_cell_angle_gamma               " + gamma.toFixed(8),
      "_space_group_name_H-M_alt       'P 1'",
      "_space_group_IT_number          1",
      "loop_",
      "  _atom_site_label",
      "  _atom_site_type_symbol",
      "  _atom_site_fract_x",
      "  _atom_site_fract_y",
      "  _atom_site_fract_z"
    );

    const siteSp = norm.site_species;
    const writeOcc = siteSp !== null || norm.occupancies !== null;
    if (writeOcc) {
      lines.push("  _atom_site_occupancy");
    }

    for (let idx = 0; idx < norm.symbols.length; idx++) {
      const sym = norm.symbols[idx];
      const fVec = frac[idx];
      const baseLbl = norm.atom_labels ? norm.atom_labels[idx] : (sym + String(idx + 1));
      if (siteSp !== null) {
        const spEntries = orderedSiteSpeciesEntries(siteSp[idx], sym);
        spEntries.forEach(([spSym, spOcc], rank) => {
          const rowLbl = rank === 0 ? baseLbl : (spSym + String(idx + 1));
          lines.push(
            "  " + quoteCifToken(rowLbl) + " " + spSym + " " +
            fVec[0].toFixed(10) + " " + fVec[1].toFixed(10) + " " + fVec[2].toFixed(10) + " " +
            Number(spOcc).toFixed(8)
          );
        });
      } else if (writeOcc && norm.occupancies !== null) {
        lines.push(
          "  " + quoteCifToken(baseLbl) + " " + sym + " " +
          fVec[0].toFixed(10) + " " + fVec[1].toFixed(10) + " " + fVec[2].toFixed(10) + " " +
          Number(norm.occupancies[idx]).toFixed(8)
        );
      } else {
        lines.push(
          "  " + quoteCifToken(baseLbl) + " " + sym + " " +
          fVec[0].toFixed(10) + " " + fVec[1].toFixed(10) + " " + fVec[2].toFixed(10)
        );
      }
    }
    return lines.join("\n") + "\n";
  }

  function padLeft(str, width) {
    return str.length >= width ? str : " ".repeat(width - str.length) + str;
  }

  function padRight(str, width) {
    return str.length >= width ? str : str + " ".repeat(width - str.length);
  }

  function writePOSCARJS(struct, opts) {
    const norm = normalizeStructureJS(struct);
    if (!norm.cell) {
      throw new Error("Writing POSCAR requires a unit cell.");
    }
    const report = assessExportFidelityJS(norm, "poscar", opts);
    if (!report.canExport) {
      throw new Error(report.blockReason);
    }
    const inv = inv3x3(norm.cell);
    if (!inv) {
      throw new Error("Unit cell matrix is singular (zero volume).");
    }

    const grouped = new Map();
    for (let i = 0; i < norm.symbols.length; i++) {
      const sym = norm.symbols[i];
      if (!grouped.has(sym)) grouped.set(sym, []);
      grouped.get(sym).push(i);
    }
    const species = Array.from(grouped.keys());
    const counts = species.map((s) => String(grouped.get(s).length));
    const frac = norm.positions.map((p) => vecMat3(p, inv));
    const sel = norm.selective_dynamics;

    const comment = String(
      (norm.metadata && norm.metadata.comment) || formatFormulaJS(norm) || "POSCAR"
    ).replace(/\n/g, " ");
    const lines = [comment, "1.0"];
    for (const row of norm.cell) {
      lines.push(
        "  " +
        padLeft(row[0].toFixed(12), 18) + " " +
        padLeft(row[1].toFixed(12), 18) + " " +
        padLeft(row[2].toFixed(12), 18)
      );
    }
    lines.push("  " + species.join("  "));
    lines.push("  " + counts.join("  "));
    if (sel !== null) {
      lines.push("Selective dynamics");
    }
    lines.push("Direct");

    for (const sym of species) {
      for (const idx of grouped.get(sym)) {
        const f = frac[idx];
        const flagSuffix = sel !== null
          ? ("  " + (sel[idx][0] ? "T" : "F") + "  " + (sel[idx][1] ? "T" : "F") + "  " + (sel[idx][2] ? "T" : "F"))
          : "";
        lines.push(
          "  " +
          padLeft(f[0].toFixed(12), 18) + " " +
          padLeft(f[1].toFixed(12), 18) + " " +
          padLeft(f[2].toFixed(12), 18) +
          flagSuffix
        );
      }
    }
    return lines.join("\n") + "\n";
  }

  function formatExtxyzStrToken(raw) {
    const cleaned = String(raw || "").replace(/\n/g, " ").trim();
    if (!cleaned) return '""';
    if (/\s/.test(cleaned) || cleaned.includes('"') || cleaned.includes("'")) {
      const escaped = cleaned.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
      return '"' + escaped + '"';
    }
    return cleaned;
  }

  function writeXYZJS(struct, opts) {
    const options = opts || {};
    const extended = Boolean(options.extended ?? false);
    const comment = options.comment !== undefined ? options.comment : null;
    const norm = normalizeStructureJS(struct);
    const nAtoms = norm.symbols.length;

    if (!extended) {
      const hdr = comment !== null
        ? String(comment)
        : String((norm.metadata && norm.metadata.comment) || formatFormulaJS(norm));
      const lines = [String(nAtoms), hdr.replace(/\n/g, " ").trim()];
      for (let i = 0; i < nAtoms; i++) {
        const p = norm.positions[i];
        lines.push(
          padRight(norm.symbols[i], 4) + " " +
          padLeft(p[0].toFixed(10), 16) + " " +
          padLeft(p[1].toFixed(10), 16) + " " +
          padLeft(p[2].toFixed(10), 16)
        );
      }
      return lines.join("\n") + "\n";
    }

    const commentParts = [];
    if (norm.cell) {
      const flat = [
        ...norm.cell[0],
        ...norm.cell[1],
        ...norm.cell[2]
      ].map((v) => Number(v).toFixed(12)).join(" ");
      commentParts.push('Lattice="' + flat + '"');
    }
    const pbcStr = norm.pbc.map((f) => (f ? "T" : "F")).join(" ");
    commentParts.push('pbc="' + pbcStr + '"');

    if (norm.energies && Object.prototype.hasOwnProperty.call(norm.energies, "total")) {
      commentParts.push("energy=" + Number(norm.energies.total.toPrecision(12)));
    }
    if (norm.energies) {
      for (const [ekey, evalNum] of Object.entries(norm.energies)) {
        if (ekey !== "total" && /^\w+$/.test(ekey)) {
          commentParts.push("energy_" + ekey + "=" + Number(Number(evalNum).toPrecision(12)));
        }
      }
    }

    const propParts = ["species:S:1", "pos:R:3"];
    const formatters = [
      (i) => padRight(norm.symbols[i], 4),
      (i) =>
        padLeft(norm.positions[i][0].toFixed(10), 16) + " " +
        padLeft(norm.positions[i][1].toFixed(10), 16) + " " +
        padLeft(norm.positions[i][2].toFixed(10), 16)
    ];

    if (norm.forces !== null) {
      propParts.push("forces:R:3");
      formatters.push(
        (i) =>
          padLeft(norm.forces[i][0].toFixed(10), 16) + " " +
          padLeft(norm.forces[i][1].toFixed(10), 16) + " " +
          padLeft(norm.forces[i][2].toFixed(10), 16)
      );
    }
    if (norm.velocities !== null) {
      propParts.push("vel:R:3");
      formatters.push(
        (i) =>
          padLeft(norm.velocities[i][0].toFixed(10), 16) + " " +
          padLeft(norm.velocities[i][1].toFixed(10), 16) + " " +
          padLeft(norm.velocities[i][2].toFixed(10), 16)
      );
    }
    if (norm.charges !== null) {
      propParts.push("charge:R:1");
      formatters.push((i) => padLeft(norm.charges[i].toFixed(10), 14));
    }
    if (norm.magnetic_moments !== null && nAtoms > 0) {
      if (Array.isArray(norm.magnetic_moments[0])) {
        propParts.push("magmom:R:3");
        formatters.push(
          (i) =>
            padLeft(norm.magnetic_moments[i][0].toFixed(10), 14) + " " +
            padLeft(norm.magnetic_moments[i][1].toFixed(10), 14) + " " +
            padLeft(norm.magnetic_moments[i][2].toFixed(10), 14)
        );
      } else {
        propParts.push("magmom:R:1");
        formatters.push((i) => padLeft(Number(norm.magnetic_moments[i]).toFixed(10), 14));
      }
    }
    if (norm.occupancies !== null) {
      propParts.push("occupancy:R:1");
      formatters.push((i) => padLeft(norm.occupancies[i].toFixed(8), 12));
    }
    if (norm.site_ids !== null) {
      propParts.push("site_id:I:1");
      formatters.push((i) => String(Math.trunc(norm.site_ids[i])));
    }
    if (norm.selective_dynamics !== null) {
      propParts.push("move_mask:L:3");
      formatters.push(
        (i) =>
          (norm.selective_dynamics[i][0] ? "T" : "F") + " " +
          (norm.selective_dynamics[i][1] ? "T" : "F") + " " +
          (norm.selective_dynamics[i][2] ? "T" : "F")
      );
    }
    if (norm.atom_labels !== null) {
      propParts.push("label:S:1");
      formatters.push((i) => formatExtxyzStrToken(norm.atom_labels[i]));
    }

    commentParts.push("Properties=" + propParts.join(":"));
    if (comment !== null) {
      const safeC = String(comment).replace(/\n/g, " ").replace(/"/g, "'").trim();
      if (safeC) commentParts.push('info="' + safeC + '"');
    }

    const lines = [String(nAtoms), commentParts.join(" ")];
    for (let i = 0; i < nAtoms; i++) {
      lines.push(formatters.map((fn) => fn(i)).join(" "));
    }
    return lines.join("\n") + "\n";
  }

  function exportStructureTextJS(struct, targetFormat, opts) {
    const options = opts || {};
    const normFmt = normalizeExportFormatJS(targetFormat);
    if (normFmt === "ase" || normFmt === "pymatgen") {
      throw new Error("Adapter target '" + normFmt + "' cannot serialize directly to a text file.");
    }
    const report = assessExportFidelityJS(struct, normFmt, options);
    if (!report.canExport) {
      throw new Error(report.blockReason);
    }
    if (normFmt === "cif") {
      return writeCIFJS(struct);
    }
    if (normFmt === "poscar" || normFmt === "vasp") {
      return writePOSCARJS(struct, options);
    }
    if (normFmt === "extxyz") {
      return writeXYZJS(struct, { ...options, extended: true });
    }
    return writeXYZJS(struct, { ...options, extended: false });
  }

  /* ======================================================================
   * 9. Geometric Measurements (Distance, Angle, Dihedral with MIC)
   * ====================================================================== */

  function measureDistanceJS(struct, i, j, useMic) {
    const norm = normalizeStructureJS(struct);
    const dr = vecSub3(norm.positions[j], norm.positions[i]);
    if (useMic !== false && norm.cell && (norm.pbc[0] || norm.pbc[1] || norm.pbc[2])) {
      return norm3(minimumImageVectorJS(norm.cell, norm.pbc, dr));
    }
    return norm3(dr);
  }

  function measureAngleJS(struct, i, j, k, useMic) {
    const norm = normalizeStructureJS(struct);
    const isPbc = useMic !== false && norm.cell && (norm.pbc[0] || norm.pbc[1] || norm.pbc[2]);
    let v1 = vecSub3(norm.positions[i], norm.positions[j]);
    let v2 = vecSub3(norm.positions[k], norm.positions[j]);
    if (isPbc) {
      v1 = minimumImageVectorJS(norm.cell, norm.pbc, v1);
      v2 = minimumImageVectorJS(norm.cell, norm.pbc, v2);
    }
    const n1 = Math.max(norm3(v1), 1e-12);
    const n2 = Math.max(norm3(v2), 1e-12);
    const cosTh = Math.max(-1.0, Math.min(1.0, dot3(v1, v2) / (n1 * n2)));
    return (Math.acos(cosTh) * 180.0) / Math.PI;
  }

  function measureDihedralJS(struct, i, j, k, l, useMic) {
    const norm = normalizeStructureJS(struct);
    const isPbc = useMic !== false && norm.cell && (norm.pbc[0] || norm.pbc[1] || norm.pbc[2]);
    let b0 = vecSub3(norm.positions[i], norm.positions[j]);
    let b1 = vecSub3(norm.positions[k], norm.positions[j]);
    let b2 = vecSub3(norm.positions[l], norm.positions[k]);
    if (isPbc) {
      b0 = minimumImageVectorJS(norm.cell, norm.pbc, b0);
      b1 = minimumImageVectorJS(norm.cell, norm.pbc, b1);
      b2 = minimumImageVectorJS(norm.cell, norm.pbc, b2);
    }
    const nb1 = Math.max(norm3(b1), 1e-12);
    const u1 = [b1[0] / nb1, b1[1] / nb1, b1[2] / nb1];
    const d0 = dot3(b0, u1);
    const d2 = dot3(b2, u1);
    const v = [b0[0] - d0 * u1[0], b0[1] - d0 * u1[1], b0[2] - d0 * u1[2]];
    const w = [b2[0] - d2 * u1[0], b2[1] - d2 * u1[1], b2[2] - d2 * u1[2]];
    const x = dot3(v, w);
    const y = dot3(cross3(u1, v), w);
    return (Math.atan2(y, x) * 180.0) / Math.PI;
  }

  const XMCrystIO = {
    VALIDATION_DISCLAIMER,
    det3x3,
    inv3x3,
    cellToCellpar,
    cellparToCell,
    lllReduceJS,
    lllReduceWithTransformJS,
    minimumImageVectorJS,
    wignerSeitzDiameterJS,
    bestFractionalShiftJS,
    formatFormulaJS,
    normalizeStructureJS,
    hasPartialOccupancyJS,
    parseAffineTermJS,
    parseSymopStringJS,
    normalizeHmSymbolJS,
    getSpaceGroupInfoJS,
    expandSpaceGroupOpsJS,
    niggliReduceJS,
    findPrimitiveCellJS,
    standardizeCellJS,
    analyzeSymmetryJS,
    validateStructureJS,
    inferBondsJS,
    inferBondOrdersJS,
    isDummyBoxMoleculeJS,
    parseCIFJS,
    parsePOSCARJS,
    parseXYZJS,
    parsePDBJS,
    parseSDFJS,
    parseCUBEJS,
    parseStructureTextJS,
    poscarSpeciesPermutationJS,
    assessExportFidelityJS,
    writeCIFJS,
    writePOSCARJS,
    writeXYZJS,
    exportStructureTextJS,
    measureDistanceJS,
    measureAngleJS,
    measureDihedralJS
  };

  root.XMCrystIO = XMCrystIO;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = XMCrystIO;
  }
})(typeof globalThis !== "undefined" ? globalThis : (typeof window !== "undefined" ? window : this));
