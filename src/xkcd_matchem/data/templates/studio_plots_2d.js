/*
 * Copyright 2026 xkcd-matchem contributors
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
 *
 * Milestone 5 Offline 2D Scientific Solvers, File Parsers, Six-Pillar
 * Canvas/SVG Plot Renderer & .xkcdmc.json v1.0 Reproducibility Bridge:
 * - Float64 quantitative solvers matching Python core/ & plots/ 1:1:
 *   computeXRDJS (Cromer-Mann LA-3816 + Lorentz-polarization + site_species),
 *   broadenSpectrumJS, expandNMRMultipletJS, computeShirleyBackgroundJS,
 *   fitBirchMurnaghanJS, and computeTrajectoryMetricsJS.
 * - Client-side scientific 2D file parsers (.csv, .tsv, .json, QE bands.dat &
 *   dos.dat, VASP DOSCAR & EIGENVAL, LOBSTER COHPCAR.lobster, Phonopy
 *   band.yaml, GROMACS .xvg) + 10 curated real scientific plot datasets.
 * - Six-Pillar 2D Canvas & standalone XML-valid SVG plot renderer with 4-tier
 *   StrokeHierarchy, ink-first typography, outward-normal clearance &
 *   un-sketched halos, straight coordinate dividers, ~100 px long-wavelength
 *   drift vs precise=true zero-wiggle mode, and sticks behind curves.
 * - .xkcdmc.json v1.0 serializer/validator & <= 80-col PEP-8 Python codegen.
 */
(function (root) {
  "use strict";

  const DEG2RAD = Math.PI / 180.0;
  const RAD2DEG = 180.0 / Math.PI;
  const MAX_PY_COL = 78;
  const PROJECT_SCHEMA_VERSION = "1.0";

  // NIST / CODATA 2022 fundamental constants matching xkcd_matchem.data.elements
  const CODATA2022 = Object.freeze({
    bohr_to_angstrom: 0.529177210544,
    hartree_to_ev: 27.211386245981,
    rydberg_to_ev: 13.6056931229905,
    ev_to_kj_mol: 96.48533212331002,
    ev_to_kcal_mol: 23.06054783061903,
    thz_to_cm_inv: 33.3564095198152,
    thz_to_mev: 4.135667696923859,
    ev_per_a3_to_gpa: 160.2176634,
    boltzmann_ev_k: 8.617333262145179e-5,
    cu_kalpha1_angstrom: 1.54059313,
    mo_kalpha1_angstrom: 0.70931713,
  });

  // Compact [Z, covalentRadiusAngstrom] lookup for Z = 1..118
  const ELEMENT_PROPS = Object.freeze({
    H: [1, 0.32], He: [2, 0.46], Li: [3, 1.33], Be: [4, 1.02], B: [5, 0.85],
    C: [6, 0.75], N: [7, 0.71], O: [8, 0.63], F: [9, 0.64], Ne: [10, 0.67],
    Na: [11, 1.55], Mg: [12, 1.39], Al: [13, 1.26], Si: [14, 1.16], P: [15, 1.11],
    S: [16, 1.03], Cl: [17, 0.99], Ar: [18, 0.96], K: [19, 1.96], Ca: [20, 1.71],
    Sc: [21, 1.48], Ti: [22, 1.36], V: [23, 1.34], Cr: [24, 1.22], Mn: [25, 1.19],
    Fe: [26, 1.16], Co: [27, 1.11], Ni: [28, 1.1], Cu: [29, 1.12], Zn: [30, 1.18],
    Ga: [31, 1.24], Ge: [32, 1.21], As: [33, 1.21], Se: [34, 1.16], Br: [35, 1.14],
    Kr: [36, 1.17], Rb: [37, 2.1], Sr: [38, 1.85], Y: [39, 1.63], Zr: [40, 1.54],
    Nb: [41, 1.47], Mo: [42, 1.38], Tc: [43, 1.28], Ru: [44, 1.25], Rh: [45, 1.25],
    Pd: [46, 1.2], Ag: [47, 1.28], Cd: [48, 1.36], In: [49, 1.42], Sn: [50, 1.4],
    Sb: [51, 1.4], Te: [52, 1.36], I: [53, 1.33], Xe: [54, 1.31], Cs: [55, 2.32],
    Ba: [56, 1.96], La: [57, 1.8], Ce: [58, 1.63], Pr: [59, 1.76], Nd: [60, 1.74],
    Pm: [61, 1.73], Sm: [62, 1.72], Eu: [63, 1.68], Gd: [64, 1.69], Tb: [65, 1.68],
    Dy: [66, 1.67], Ho: [67, 1.66], Er: [68, 1.65], Tm: [69, 1.64], Yb: [70, 1.7],
    Lu: [71, 1.62], Hf: [72, 1.52], Ta: [73, 1.46], W: [74, 1.37], Re: [75, 1.31],
    Os: [76, 1.29], Ir: [77, 1.22], Pt: [78, 1.23], Au: [79, 1.24], Hg: [80, 1.33],
    Tl: [81, 1.44], Pb: [82, 1.44], Bi: [83, 1.51], Po: [84, 1.45], At: [85, 1.47],
    Rn: [86, 1.42], Fr: [87, 2.23], Ra: [88, 2.01], Ac: [89, 1.86], Th: [90, 1.75],
    Pa: [91, 1.69], U: [92, 1.7], Np: [93, 1.71], Pu: [94, 1.72], Am: [95, 1.66],
    Cm: [96, 1.66], Bk: [97, 1.68], Cf: [98, 1.68], Es: [99, 1.65], Fm: [100, 1.67],
    Md: [101, 1.73], No: [102, 1.76], Lr: [103, 1.61], Rf: [104, 1.57], Db: [105, 1.49],
    Sg: [106, 1.43], Bh: [107, 1.41], Hs: [108, 1.34], Mt: [109, 1.29], Ds: [110, 1.28],
    Rg: [111, 1.21], Cn: [112, 1.22], Nh: [113, 1.36], Fl: [114, 1.43], Mc: [115, 1.62],
    Lv: [116, 1.75], Ts: [117, 1.65], Og: [118, 1.57],
  });

  // Cromer & Mann (1967) LA-3816 Table II neutral 9-parameter coefficients
  // [a1, a2, a3, a4, b1, b2, b3, b4, c] matching xkcd_matchem.data.scattering.
  // Offline HTML bundles inject full window.XM_CROMER_MANN and retain a compact
  // 28-element standalone fallback here.
  const BUILT_IN_CROMER_MANN = Object.freeze(/* @xm-standalone-start:{C:[1.93019,1.87812,1.57415,0.37108,12.7188,28.6498,0.59645,65.0337,0.24637],N:[12.7913,3.28546,1.76483,0.54709,0.02064,10.7018,30.7773,1.48044,-11.3926],O:[2.95648,2.4524,1.5051,0.78135,13.8964,5.91765,0.34537,34.0811,0.30413],F:[3.30393,3.01753,1.35754,0.83645,11.2651,4.66504,0.3376,27.9898,0.48398],Na:[5.264,2.17549,1.3669,1.08859,4.02579,10.4796,0.84222,133.617,1.09912],Mg:[5.59229,2.68206,1.72235,0.73055,4.41142,1.36549,93.4885,32.5281,1.26883],Al:[5.35047,2.92451,2.27509,1.16531,3.48665,1.20535,42.6051,107.17,1.28489],Si:[5.79411,3.2239,2.42795,1.32149,2.57104,34.1775,0.86937,85.341,1.23139],P:[6.92073,4.14396,2.01697,1.5386,1.83778,27.0198,0.21318,67.1086,0.3787],S:[7.18742,5.88671,5.15858,1.64403,1.4328,0.02865,22.1101,55.4651,-3.87732],Cl:[9.83957,7.53181,6.071,1.87128,-0.00053,1.11119,18.0846,45.3666,-8.3143],K:[8.11756,7.48062,1.07795,0.97218,12.6684,0.76409,211.222,37.2727,1.35009],Ca:[8.60272,7.50769,1.75117,0.96216,10.2636,0.62794,149.301,60.2274,1.1743],Ti:[9.54969,7.60067,2.17223,1.75438,7.60579,0.45899,109.099,27.5715,0.91762],Cr:[10.4757,7.51402,3.50115,1.54902,6.01658,0.37426,19.0654,97.4599,0.95226],Mn:[11.2519,7.36935,3.04107,2.27703,5.34818,0.34373,17.4089,84.2139,1.05195],Fe:[11.9185,7.04848,3.34326,2.27228,4.87394,0.34023,15.933,79.0339,1.40818],Co:[12.6153,6.62642,3.57722,2.25644,4.48994,0.35459,14.8402,74.7352,1.91452],Ni:[13.3239,6.18746,3.74792,2.23195,4.17742,0.38682,14.0123,71.1195,2.49899],Cu:[13.9352,5.84833,4.64221,1.44753,3.97779,0.44555,13.3971,74.1605,3.11686],Zn:[14.6744,5.62816,3.9254,2.16398,3.71486,0.50033,12.8862,65.4071,3.59838],Mo:[19.3885,11.8308,3.75919,1.46772,0.97877,10.0885,31.9738,117.932,5.55047],Ru:[19.4316,13.7309,4.26537,1.2872,0.82092,8.97737,28.2621,111.501,5.28192],Rh:[19.4524,14.6845,4.5024,1.2474,0.75019,8.42622,26.1564,107.78,5.11007],Pd:[19.5123,15.38,5.3833,0.81015,0.68583,7.95714,23.1808,65.9295,4.91427],Ag:[19.5284,16.5811,4.9915,1.21404,0.62387,7.39504,22.2282,100.226,4.68114],Pt:[36.8102,13.0747,11.3323,2.31421,1.04422,6.0734,15.7018,73.3375,14.4526],Au:[37.3027,14.9306,10.3425,2.01229,1.0081,6.5255,16.51,76.9117,14.3992],Lr:[36.3813,33.1999,16.6469,3.31406,0.40165,3.13608,13.7255,119.377,13.4313]} */ {
    He: [0.76844, 0.72694, 0.27631, 0.21572, 10.9071, 4.30779, 1.33127, 25.6848, 0.01249],
    Li: [0.99279, 0.87402, 0.8424, 0.23101, 4.33979, 1.26006, 98.7088, 212.088, 0.05988],
    Be: [2.22744, 1.55249, 1.4006, 0.5829, 0.04965, 42.9165, 1.66379, 100.361, -1.76339],
    B: [2.03876, 1.41491, 1.11609, 0.73273, 23.0888, 0.97848, 59.8985, 0.08538, -0.30409],
    C: [1.93019, 1.87812, 1.57415, 0.37108, 12.7188, 28.6498, 0.59645, 65.0337, 0.24637],
    N: [12.7913, 3.28546, 1.76483, 0.54709, 0.02064, 10.7018, 30.7773, 1.48044, -11.3926],
    O: [2.95648, 2.4524, 1.5051, 0.78135, 13.8964, 5.91765, 0.34537, 34.0811, 0.30413],
    F: [3.30393, 3.01753, 1.35754, 0.83645, 11.2651, 4.66504, 0.3376, 27.9898, 0.48398],
    Ne: [3.71272, 3.52631, 1.19237, 0.8308, 3.91091, 9.63126, 0.40483, 23.9546, 0.73728],
    Na: [5.264, 2.17549, 1.3669, 1.08859, 4.02579, 10.4796, 0.84222, 133.617, 1.09912],
    Mg: [5.59229, 2.68206, 1.72235, 0.73055, 4.41142, 1.36549, 93.4885, 32.5281, 1.26883],
    Al: [5.35047, 2.92451, 2.27509, 1.16531, 3.48665, 1.20535, 42.6051, 107.17, 1.28489],
    Si: [5.79411, 3.2239, 2.42795, 1.32149, 2.57104, 34.1775, 0.86937, 85.341, 1.23139],
    P: [6.92073, 4.14396, 2.01697, 1.5386, 1.83778, 27.0198, 0.21318, 67.1086, 0.3787],
    S: [7.18742, 5.88671, 5.15858, 1.64403, 1.4328, 0.02865, 22.1101, 55.4651, -3.87732],
    Cl: [9.83957, 7.53181, 6.071, 1.87128, -0.00053, 1.11119, 18.0846, 45.3666, -8.3143],
    Ar: [16.8752, 8.32256, 6.91326, 2.18515, -0.01456, 0.8331, 14.9177, 37.2256, -16.2972],
    K: [8.11756, 7.48062, 1.07795, 0.97218, 12.6684, 0.76409, 211.222, 37.2727, 1.35009],
    Ca: [8.60272, 7.50769, 1.75117, 0.96216, 10.2636, 0.62794, 149.301, 60.2274, 1.1743],
    Sc: [9.06482, 7.55526, 2.05017, 1.28745, 8.77431, 0.53306, 123.88, 36.889, 1.03849],
    Ti: [9.54969, 7.60067, 2.17223, 1.75438, 7.60579, 0.45899, 109.099, 27.5715, 0.91762],
    V: [10.0661, 7.6142, 2.23551, 2.2317, 6.67721, 0.40322, 98.5954, 22.572, 0.84574],
    Cr: [10.4757, 7.51402, 3.50115, 1.54902, 6.01658, 0.37426, 19.0654, 97.4599, 0.95226],
    Mn: [11.2519, 7.36935, 3.04107, 2.27703, 5.34818, 0.34373, 17.4089, 84.2139, 1.05195],
    Fe: [11.9185, 7.04848, 3.34326, 2.27228, 4.87394, 0.34023, 15.933, 79.0339, 1.40818],
    Co: [12.6153, 6.62642, 3.57722, 2.25644, 4.48994, 0.35459, 14.8402, 74.7352, 1.91452],
    Ni: [13.3239, 6.18746, 3.74792, 2.23195, 4.17742, 0.38682, 14.0123, 71.1195, 2.49899],
    Cu: [13.9352, 5.84833, 4.64221, 1.44753, 3.97779, 0.44555, 13.3971, 74.1605, 3.11686],
    Zn: [14.6744, 5.62816, 3.9254, 2.16398, 3.71486, 0.50033, 12.8862, 65.4071, 3.59838],
    Ga: [15.3412, 5.7415, 3.10733, 2.52764, 3.63868, 0.6564, 16.0719, 70.7609, 4.26842],
    Ge: [15.4378, 6.00432, 3.05158, 2.93572, 3.39715, 0.73097, 18.9533, 63.7969, 4.56068],
    As: [15.4043, 6.13723, 3.74679, 3.0139, 3.07517, 0.74113, 21.0014, 57.7446, 4.69149],
    Se: [15.5372, 5.98288, 4.83996, 2.93549, 2.7153, 0.68962, 21.0079, 52.4308, 4.70026],
    Br: [15.9934, 6.02439, 5.51599, 2.88716, 2.35651, 19.7393, 0.58143, 47.3323, 4.57602],
    Kr: [16.8494, 7.1979, 4.92564, 2.91606, 2.01856, 18.0409, 0.39741, 42.5054, 4.10864],
    Rb: [11.4809, 9.46904, 9.16981, 1.42608, 1.0814, 18.28, 2.38825, 185.293, 5.43921],
    Sr: [11.6164, 9.73009, 8.68081, 2.60986, 1.85574, 14.6109, 0.89852, 139.83, 5.34841],
    Y: [19.0567, 6.50783, 4.81524, 2.84786, 1.24615, 9.68019, 18.8903, 121.353, 5.76121],
    Zr: [19.2273, 10.1378, 2.48177, 2.42892, 1.15488, 10.7877, 120.126, 33.3722, 5.71886],
    Nb: [19.3496, 10.8737, 3.47687, 1.64516, 1.06626, 10.5977, 32.6174, 120.397, 5.65073],
    Mo: [19.3885, 11.8308, 3.75919, 1.46772, 0.97877, 10.0885, 31.9738, 117.932, 5.55047],
    Tc: [19.3597, 12.8087, 3.41372, 1.99926, 0.89356, 9.27497, 32.3513, 107.406, 5.41556],
    Ru: [19.4316, 13.7309, 4.26537, 1.2872, 0.82092, 8.97737, 28.2621, 111.501, 5.28192],
    Rh: [19.4524, 14.6845, 4.5024, 1.2474, 0.75019, 8.42622, 26.1564, 107.78, 5.11007],
    Pd: [19.5123, 15.38, 5.3833, 0.81015, 0.68583, 7.95714, 23.1808, 65.9295, 4.91427],
    Ag: [19.5284, 16.5811, 4.9915, 1.21404, 0.62387, 7.39504, 22.2282, 100.226, 4.68114],
    Cd: [19.5528, 17.5717, 4.47374, 1.98562, 0.56604, 6.7963, 21.2907, 85.2777, 4.41158],
    In: [19.5872, 18.7169, 4.02722, 2.51452, 0.5151, 6.2943, 22.7308, 88.5675, 4.14542],
    Sn: [19.6527, 19.5108, 3.86895, 3.14764, 0.46604, 5.76321, 24.0627, 78.1533, 3.81227],
    Sb: [20.0755, 19.7766, 4.30389, 3.44952, 5.24328, 0.41858, 26.0178, 70.1646, 3.38881],
    Te: [20.4608, 20.0336, 5.38664, 3.33079, 4.74225, 0.37041, 27.3458, 65.0573, 2.78462],
    I: [20.7492, 20.564, 6.86158, 2.97589, 4.27091, 0.3196, 27.3186, 61.5375, 1.84739],
    Xe: [21.6679, 21.0085, 8.43382, 2.62265, 0.26422, 3.83526, 26.2297, 58.483, 0.26635],
    Cs: [22.3163, 21.1792, 10.7332, 1.46163, 0.23092, 3.49464, 25.1864, 232.829, -0.70709],
    Ba: [27.7489, 21.3777, 11.04, 2.68186, 0.15152, 3.09817, 20.6774, 178.819, -6.85854],
    La: [33.2109, 21.7181, 11.6222, 3.17239, 0.1104, 2.83641, 19.3886, 144.438, -12.7404],
    Ce: [29.41, 22.2428, 11.9818, 3.19259, 0.12335, 2.74837, 18.3794, 139.603, -8.8456],
    Pr: [22.922, 22.2518, 12.2269, 2.72431, 2.78604, 0.18015, 17.6663, 160.915, -1.1393],
    Nd: [23.4069, 19.7073, 12.5016, 2.7285, 2.71587, 0.2095, 16.9122, 156.556, 1.64038],
    Pm: [23.848, 17.5535, 12.7324, 2.72975, 2.65746, 0.2478, 16.2463, 152.682, 4.12018],
    Sm: [24.2242, 15.9132, 12.9238, 2.72836, 2.60993, 0.29475, 15.6554, 149.221, 6.19355],
    Eu: [24.5148, 14.8058, 13.0799, 2.72477, 2.57255, 0.3493, 15.128, 146.103, 7.85731],
    Gd: [24.4004, 14.0308, 13.1754, 3.24472, 2.47491, 0.40238, 14.467, 119.738, 9.12488],
    Tb: [24.3736, 13.8649, 13.251, 3.24435, 2.46637, 0.47517, 14.0424, 117.446, 10.242],
    Dy: [24.6193, 14.2735, 13.3567, 2.70316, 2.52208, 0.54558, 13.8487, 138.385, 11.029],
    Ho: [24.3162, 14.9012, 13.3895, 2.69309, 2.52724, 0.61572, 13.5041, 136.246, 11.6817],
    Er: [23.8201, 15.8796, 13.3938, 2.6819, 2.54419, 0.68445, 13.1932, 134.282, 12.2062],
    Tm: [23.1386, 17.1707, 13.3703, 2.66981, 2.5732, 0.74948, 12.9126, 132.468, 12.6322],
    Yb: [22.3028, 18.7202, 13.32, 2.65701, 2.61393, 0.80868, 12.659, 130.783, 12.9818],
    Lu: [21.1866, 20.176, 13.0532, 3.2119, 0.88654, 2.6861, 12.2746, 107.128, 13.3489],
    Hf: [24.6725, 17.2295, 12.8069, 3.5597, 0.974, 2.89038, 12.2897, 93.4381, 13.7049],
    Ta: [28.1757, 14.4288, 12.6412, 3.74436, 1.04034, 3.20784, 12.5054, 85.0183, 13.9824],
    W: [31.0935, 12.5273, 12.3769, 3.79138, 1.07885, 12.8331, 3.63298, 79.7647, 14.1842],
    Re: [33.2961, 12.3497, 11.2819, 3.72367, 1.09315, 13.2559, 4.16736, 76.5562, 14.3239],
    Os: [34.8667, 11.9524, 11.1851, 3.56436, 1.0884, 13.8042, 4.79179, 75.1399, 14.4097],
    Ir: [35.9454, 11.998, 11.2501, 3.34312, 1.06924, 5.43443, 14.4983, 74.7918, 14.4449],
    Pt: [36.8102, 13.0747, 11.3323, 2.31421, 1.04422, 6.0734, 15.7018, 73.3375, 14.4526],
    Au: [37.3027, 14.9306, 10.3425, 2.01229, 1.0081, 6.5255, 16.51, 76.9117, 14.3992],
    Hg: [37.5186, 17.0353, 8.51121, 2.6334, 0.96455, 6.65786, 16.8438, 76.7228, 14.2911],
    Tl: [37.6947, 19.7195, 6.3829, 3.0096, 0.92263, 6.78248, 19.2435, 85.9267, 14.18],
    Pb: [37.7383, 21.3394, 5.17527, 3.71604, 0.87755, 6.58964, 21.2437, 78.8094, 14.0203],
    Bi: [37.7143, 22.4542, 4.84549, 4.14816, 0.83222, 6.27051, 24.4693, 72.1558, 13.8301],
    Po: [37.6297, 23.1323, 5.59203, 4.04218, 0.7864, 5.86644, 27.8678, 68.1617, 13.5991],
    At: [37.4971, 23.5635, 7.15953, 3.45924, 0.74012, 5.42694, 29.835, 66.3564, 13.3183],
    Rn: [37.3308, 23.8933, 9.02222, 2.77349, 0.69354, 4.98696, 30.0338, 65.5799, 12.9796],
    Fr: [37.1902, 24.1306, 11.5026, 1.4798, 0.65303, 4.61305, 29.2597, 257.965, 12.6868],
    Ra: [36.982, 24.2495, 11.8719, 2.72428, 0.60394, 4.17857, 24.3782, 200.024, 12.1642],
    Ac: [36.8705, 24.7131, 12.3889, 3.26501, 0.56458, 3.88776, 23.1506, 161.726, 11.7484],
    Th: [36.7754, 25.2506, 13.0681, 3.63791, 0.5251, 3.61658, 22.341, 139.164, 11.2497],
    Pa: [37.1457, 25.2998, 13.7846, 3.29611, 0.5202, 3.663, 20.6539, 150.973, 11.4561],
    U: [37.2808, 25.6563, 14.3501, 3.30732, 0.50239, 3.58562, 19.6342, 146.633, 11.3864],
    Np: [37.3968, 26.0671, 14.8366, 3.31586, 0.48676, 3.52325, 18.7419, 142.798, 11.3632],
    Pu: [37.6407, 26.5603, 15.4492, 2.79814, 0.47976, 3.57178, 17.9814, 165.232, 11.5358],
    Am: [37.6909, 27.1436, 15.7842, 2.796, 0.46617, 3.52195, 17.3069, 161.931, 11.5685],
    Cm: [37.5543, 27.6657, 15.8858, 3.32758, 0.44932, 3.38713, 16.6498, 133.547, 11.5431],
    Bk: [37.5273, 28.3202, 16.1181, 3.32793, 0.4393, 3.35014, 16.1, 131.027, 11.6823],
    Cf: [37.6111, 29.2465, 16.4566, 2.78216, 0.43255, 3.39285, 15.6791, 153.766, 11.8853],
    Es: [37.4979, 30.0495, 16.5881, 2.77596, 0.42353, 3.35234, 15.2381, 151.474, 12.0698],
    Fm: [37.338, 30.8936, 16.6818, 2.76929, 0.41562, 3.31193, 14.8362, 149.344, 12.2983],
    Md: [37.1301, 31.7721, 16.7422, 2.76232, 0.40883, 3.27132, 14.4683, 147.353, 12.5741],
    No: [36.8731, 32.6784, 16.7732, 2.75513, 0.40324, 3.23045, 14.1302, 145.481, 12.9008],
    Lr: [36.3813, 33.1999, 16.6469, 3.31406, 0.40165, 3.13608, 13.7255, 119.377, 13.4313],
  } /* @xm-standalone-end */);

  // ---------------------------------------------------------------------------
  // 1. Exact 9 ThemePresets, Palettes, WCAG 2.1 Contrast & 4-Tier Stroke Scale
  // ---------------------------------------------------------------------------

  function mkThemePreset(name, s, l, r, bg, ink, grid, ga, lw, fs, ts, dpi) {
    return Object.freeze({
      name,
      font: "Patrick Hand",
      sketch_scale: s,
      sketch_length: l,
      sketch_randomness: r,
      figure_facecolor: bg,
      axes_facecolor: bg,
      ink_color: ink,
      grid,
      grid_alpha: ga,
      linewidth: lw,
      font_size: fs,
      title_size: ts,
      dpi,
    });
  }

  const THEME_PRESETS = Object.freeze({
    classic: mkThemePreset("classic", 1.0, 100.0, 2.0, "#FFFFFF", "#111111", false, 0.25, 1.8, 12.0, 14.0, 160),
    notebook: mkThemePreset("notebook", 0.85, 110.0, 1.8, "#FFFFFF", "#111111", true, 0.30, 1.7, 11.0, 13.0, 140),
    poster: mkThemePreset("poster", 0.8, 115.0, 1.7, "#FFFFFF", "#111111", false, 0.20, 2.2, 13.0, 16.0, 200),
    minimal: mkThemePreset("minimal", 0.45, 135.0, 1.3, "#FFFFFF", "#111111", false, 0.20, 1.5, 11.0, 13.0, 160),
    dark_chalk: mkThemePreset("dark_chalk", 1.05, 95.0, 2.1, "#181C24", "#F2EFE9", true, 0.18, 1.9, 12.0, 14.0, 160),
    blueprint: mkThemePreset("blueprint", 0.85, 110.0, 1.7, "#163A5F", "#F0F6FC", true, 0.28, 1.8, 12.0, 14.0, 160),
    talk_16x9: mkThemePreset("talk_16x9", 0.85, 115.0, 1.6, "#FFFFFF", "#111111", false, 0.22, 2.2, 14.5, 18.0, 180),
    talk_dark: mkThemePreset("talk_dark", 0.95, 105.0, 1.8, "#181C24", "#F2EFE9", true, 0.20, 2.2, 14.5, 18.0, 180),
    graphical_abstract: mkThemePreset("graphical_abstract", 0.75, 120.0, 1.5, "#FFFFFF", "#111111", false, 0.20, 1.6, 10.5, 12.5, 300),
  });

  const PALETTES = Object.freeze({
    okabe_ito: Object.freeze([
      "#000000",
      "#E69F00",
      "#56B4E9",
      "#009E73",
      "#F0E442",
      "#0072B2",
      "#D55E00",
      "#CC79A7",
    ]),
    pastel: Object.freeze([
      "#4E79A7",
      "#F28E2B",
      "#59A14F",
      "#E15759",
      "#76B7B2",
      "#B07AA1",
      "#EDC948",
      "#9C755F",
    ]),
    vibrant: Object.freeze([
      "#0072B2",
      "#D55E00",
      "#009E73",
      "#CC79A7",
      "#E69F00",
      "#56B4E9",
      "#332288",
      "#882255",
    ]),
  });

  function round2(val) {
    return Math.round(Number(val) * 100) / 100;
  }

  function clamp(val, lo, hi) {
    return Math.max(lo, Math.min(hi, val));
  }

  function parseHexRgb(color) {
    const raw = String(color || "#111111").trim();
    if (raw.startsWith("#")) {
      const hex = raw.slice(1);
      if (hex.length === 3) {
        return [
          parseInt(hex[0] + hex[0], 16) / 255,
          parseInt(hex[1] + hex[1], 16) / 255,
          parseInt(hex[2] + hex[2], 16) / 255,
        ];
      }
      if (hex.length >= 6) {
        return [
          parseInt(hex.slice(0, 2), 16) / 255,
          parseInt(hex.slice(2, 4), 16) / 255,
          parseInt(hex.slice(4, 6), 16) / 255,
        ];
      }
    }
    if (raw.toLowerCase() === "white") return [1, 1, 1];
    if (raw.toLowerCase() === "black") return [0, 0, 0];
    return [0.067, 0.067, 0.067];
  }

  function rgbToHex(rgb) {
    const toByte = (v) =>
      Math.max(0, Math.min(255, Math.round(Number(v) * 255)))
        .toString(16)
        .padStart(2, "0");
    return ("#" + toByte(rgb[0]) + toByte(rgb[1]) + toByte(rgb[2])).toUpperCase();
  }

  function linearizeChannel(val) {
    return val <= 0.04045 ? val / 12.92 : Math.pow((val + 0.055) / 1.055, 2.4);
  }

  function relativeLuminanceJS(color) {
    const rgb = parseHexRgb(color);
    return (
      0.2126 * linearizeChannel(rgb[0]) +
      0.7152 * linearizeChannel(rgb[1]) +
      0.0722 * linearizeChannel(rgb[2])
    );
  }

  function wcagContrastRatioJS(fgColor, bgColor) {
    const lumFg = relativeLuminanceJS(fgColor);
    const lumBg = relativeLuminanceJS(bgColor);
    const hi = Math.max(lumFg, lumBg);
    const lo = Math.min(lumFg, lumBg);
    return (hi + 0.05) / (lo + 0.05);
  }

  function isDarkBackgroundJS(bgColor) {
    return relativeLuminanceJS(bgColor) < 0.18;
  }

  function blendColorsJS(colorA, colorB, weightB) {
    const a = parseHexRgb(colorA);
    const b = parseHexRgb(colorB);
    const w = clamp(Number(weightB), 0.0, 1.0);
    return rgbToHex([
      a[0] + (b[0] - a[0]) * w,
      a[1] + (b[1] - a[1]) * w,
      a[2] + (b[2] - a[2]) * w,
    ]);
  }

  function ensureWcagColorJS(fgColor, bgColor, minRatio) {
    const ratioReq = minRatio == null ? 4.5 : Number(minRatio);
    const fgHex = rgbToHex(parseHexRgb(fgColor));
    if (wcagContrastRatioJS(fgHex, bgColor) >= ratioReq) return fgHex;
    let target = isDarkBackgroundJS(bgColor) ? "#FFFFFF" : "#111111";
    if (wcagContrastRatioJS(target, bgColor) < ratioReq) {
      target =
        wcagContrastRatioJS("#FFFFFF", bgColor) >=
        wcagContrastRatioJS("#000000", bgColor)
          ? "#FFFFFF"
          : "#000000";
    }
    if (wcagContrastRatioJS(target, bgColor) <= ratioReq) return target;
    let lo = 0.0;
    let hi = 1.0;
    for (let k = 0; k < 18; k += 1) {
      const mid = 0.5 * (lo + hi);
      const cand = blendColorsJS(fgHex, target, mid);
      if (wcagContrastRatioJS(cand, bgColor) >= ratioReq) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    return blendColorsJS(fgHex, target, hi);
  }

  function getThemePresetJS(preset) {
    if (preset && typeof preset === "object" && preset.ink_color) {
      return preset;
    }
    const key = String(preset || "classic").trim().toLowerCase();
    return THEME_PRESETS[key] || THEME_PRESETS.classic;
  }

  function getPaletteJS(palette) {
    if (Array.isArray(palette) && palette.length > 0) {
      return palette.map(String);
    }
    const key = String(palette || "okabe_ito").trim().toLowerCase();
    return (PALETTES[key] || PALETTES.okabe_ito).slice();
  }

  function strokeWeightsJS(preset) {
    const p = getThemePresetJS(preset);
    const base = Number(p.linewidth || 1.8);
    return {
      primary: round2(base),
      frame: round2(Math.max(base, base * 1.06)),
      overlay: round2(Math.max(1.05, base * 0.70)),
      guide: round2(Math.max(0.75, base * 0.52)),
      leader: round2(Math.max(0.90, base * 0.60)),
    };
  }

  function themeMutedGuideJS(bgColor) {
    const raw = String(bgColor || "#FFFFFF").trim().toLowerCase();
    if (raw === "#163a5f") return "#3A6EA5";
    if (isDarkBackgroundJS(raw)) return "#94A3B8";
    return "#5A6270";
  }

  function themeSeriesColorJS(color, bgColor, inkCol, minRatio) {
    const ratio = minRatio == null ? 3.5 : Number(minRatio);
    const low = String(color || "#0072B2").trim().toLowerCase();
    if (!isDarkBackgroundJS(bgColor)) {
      if (low === "#f0e442") return "#D55E00";
      return String(color);
    }
    if (low === "#000000" || low === "black" || low === "k") {
      return String(inkCol || "#F2EFE9");
    }
    if (low === "#0072b2") return "#56B4E9";
    return ensureWcagColorJS(color, bgColor, ratio);
  }

  function resolvePlotThemeJS(optsInput) {
    const opts = optsInput || {};
    const presetObj = getThemePresetJS(opts.preset || "classic");
    const bg = String(opts.background || presetObj.axes_facecolor);
    const figBg = String(opts.figureBackground || opts.background || presetObj.figure_facecolor);
    const ink = String(opts.ink || presetObj.ink_color);
    const sw = strokeWeightsJS(presetObj);
    const rawPalette = getPaletteJS(opts.palette || "okabe_ito");
    const seriesColors = [
      themeSeriesColorJS(rawPalette[5 % rawPalette.length], bg, ink),
      themeSeriesColorJS(rawPalette[6 % rawPalette.length], bg, ink),
      themeSeriesColorJS(rawPalette[3 % rawPalette.length], bg, ink),
      themeSeriesColorJS(rawPalette[1 % rawPalette.length], bg, ink),
      themeSeriesColorJS(rawPalette[2 % rawPalette.length], bg, ink),
      themeSeriesColorJS(rawPalette[7 % rawPalette.length], bg, ink),
      themeSeriesColorJS(rawPalette[0], bg, ink),
    ];
    const precise =
      opts.precise != null
        ? Boolean(opts.precise)
        : opts.precise_mode != null
        ? Boolean(opts.precise_mode)
        : opts.wiggle != null
        ? Math.abs(Number(opts.wiggle)) <= 1e-3
        : false;
    const sketchScale = precise
      ? 0.0
      : opts.wiggle != null
      ? Number(opts.wiggle)
      : Number(presetObj.sketch_scale);
    return {
      presetName: presetObj.name,
      preset: presetObj,
      fontFamily: String(opts.fontFamily || opts.font_family || presetObj.font || "Patrick Hand"),
      bg,
      figBg,
      ink,
      guide: themeMutedGuideJS(bg),
      isDark: isDarkBackgroundJS(bg),
      sw,
      rawPalette,
      seriesColors,
      precise,
      sketchScale,
      sketchLength: Number(presetObj.sketch_length || 100.0),
      grid: opts.grid != null ? Boolean(opts.grid) : Boolean(presetObj.grid),
      gridAlpha: Number(presetObj.grid_alpha || 0.22),
      fontSize: Number(opts.fontSize || presetObj.font_size || 12.0),
      titleSize: Number(opts.titleSize || presetObj.title_size || 14.0),
    };
  }

  // ---------------------------------------------------------------------------
  // 2. Float64 Linear Algebra & Quantitative Scientific Solvers
  // ---------------------------------------------------------------------------

  function cleanElementSymbolJS(rawSym) {
    const cleaned = String(rawSym || "")
      .trim()
      .replace(/[^A-Za-z]/g, "");
    if (!cleaned) return "C";
    if (cleaned.length >= 2) {
      const two = cleaned[0].toUpperCase() + cleaned[1].toLowerCase();
      if (Object.prototype.hasOwnProperty.call(ELEMENT_PROPS, two)) return two;
    }
    const one = cleaned[0].toUpperCase();
    if (Object.prototype.hasOwnProperty.call(ELEMENT_PROPS, one)) return one;
    throw new Error(`Unknown chemical element symbol "${rawSym}".`);
  }

  function det3x3(m) {
    return (
      m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
      m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
      m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    );
  }

  function inv3x3(m) {
    const d = det3x3(m);
    if (!Number.isFinite(d) || Math.abs(d) < 1e-14) {
      throw new Error("Singular 3x3 lattice cell matrix.");
    }
    const invD = 1.0 / d;
    return [
      [
        (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * invD,
        (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * invD,
        (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * invD,
      ],
      [
        (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * invD,
        (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * invD,
        (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * invD,
      ],
      [
        (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * invD,
        (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * invD,
        (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * invD,
      ],
    ];
  }

  function norm3(v) {
    return Math.hypot(v[0], v[1], v[2]);
  }

  function dot3(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function cross3(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }

  function vecMat3(v, m) {
    return [
      v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
      v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
      v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2],
    ];
  }

  function gcdInt(a, b) {
    let x = Math.abs(Math.round(a));
    let y = Math.abs(Math.round(b));
    while (y !== 0) {
      const t = x % y;
      x = y;
      y = t;
    }
    return x;
  }

  function formatHillFormulaSimple(symbols, reduce) {
    const counts = {};
    for (const s of symbols) {
      const sym = cleanElementSymbolJS(s);
      counts[sym] = (counts[sym] || 0) + 1;
    }
    const keys = Object.keys(counts);
    if (!keys.length) return "";
    let div = 1;
    if (reduce) {
      div = counts[keys[0]];
      for (let i = 1; i < keys.length; i += 1) {
        div = gcdInt(div, counts[keys[i]]);
      }
      if (div <= 0) div = 1;
    }
    let ordered;
    if (Object.prototype.hasOwnProperty.call(counts, "C")) {
      const rest = keys.filter((k) => k !== "C" && k !== "H").sort();
      ordered = ["C", ...(counts.H ? ["H"] : []), ...rest];
    } else {
      ordered = keys.sort();
    }
    return ordered
      .map((k) => {
        const c = Math.round(counts[k] / div);
        return c === 1 ? k : `${k}${c}`;
      })
      .join("");
  }

  function resolveCromerMannEntry(sym, explicitTable) {
    const tables = [
      explicitTable,
      root && root.XM_CROMER_MANN ? root.XM_CROMER_MANN : null,
      BUILT_IN_CROMER_MANN,
    ];
    for (const tbl of tables) {
      if (tbl && typeof tbl === "object" && tbl[sym]) {
        const raw = tbl[sym];
        if (Array.isArray(raw) && raw.length >= 9) {
          return raw;
        }
        if (Array.isArray(raw.a) && Array.isArray(raw.b) && raw.c != null) {
          return [
            raw.a[0], raw.a[1], raw.a[2], raw.a[3],
            raw.b[0], raw.b[1], raw.b[2], raw.b[3],
            raw.c,
          ];
        }
      }
    }
    return null;
  }

  function atomicFormFactorJS(symbol, sInvAngstrom, cromerMannTable) {
    const sym = cleanElementSymbolJS(symbol);
    const props = ELEMENT_PROPS[sym];
    const zNum = props[0];
    const evaluateScalar = (s) => {
      const s2 = s * s;
      if (zNum === 1) {
        const hPref = Math.pow(2.0 * Math.PI * CODATA2022.bohr_to_angstrom, 2);
        const denom = 1.0 + hPref * s2;
        return 1.0 / (denom * denom);
      }
      let coeffs = resolveCromerMannEntry(sym, cromerMannTable);
      let scale = 1.0;
      if (!coeffs) {
        coeffs = BUILT_IN_CROMER_MANN.Lr;
        scale = zNum / 103.0;
      }
      const gSum =
        coeffs[0] * Math.exp(-coeffs[4] * s2) +
        coeffs[1] * Math.exp(-coeffs[5] * s2) +
        coeffs[2] * Math.exp(-coeffs[6] * s2) +
        coeffs[3] * Math.exp(-coeffs[7] * s2);
      return (coeffs[8] + gSum) * scale;
    };

    if (Array.isArray(sInvAngstrom) || ArrayBuffer.isView(sInvAngstrom)) {
      const out = new Float64Array(sInvAngstrom.length);
      for (let i = 0; i < sInvAngstrom.length; i += 1) {
        out[i] = evaluateScalar(Number(sInvAngstrom[i]));
      }
      return out;
    }
    return evaluateScalar(Number(sInvAngstrom));
  }

  // Weideman (1994) 32-term rational approximation of Faddeeva w(z) for Voigt
  const _FADDEEVA_N = 32;
  const _FADDEEVA_L = Math.sqrt(_FADDEEVA_N / Math.SQRT2);
  const _FADDEEVA_COEFFS = (function () {
    const mGrid = 2 * _FADDEEVA_N;
    const a = new Float64Array(_FADDEEVA_N);
    for (let n = 1; n <= _FADDEEVA_N; n += 1) {
      let sum = 0.0;
      for (let j = -(mGrid - 1); j <= mGrid - 1; j += 1) {
        const theta = (j * Math.PI) / mGrid;
        const t = _FADDEEVA_L * Math.tan(0.5 * theta);
        const f = (_FADDEEVA_L * _FADDEEVA_L + t * t) * Math.exp(-t * t);
        sum += f * Math.cos(n * theta);
      }
      a[n - 1] = sum / (2.0 * mGrid);
    }
    return a;
  })();

  function voigtProfileScalarJS(dx, sigma, gamma) {
    if (sigma <= 1e-13) {
      return (gamma / Math.PI) / (dx * dx + gamma * gamma);
    }
    if (gamma <= 1e-13) {
      return (
        Math.exp(-0.5 * Math.pow(dx / sigma, 2)) /
        (sigma * Math.sqrt(2.0 * Math.PI))
      );
    }
    const invS2 = 1.0 / (sigma * Math.SQRT2);
    const x = Math.abs(dx) * invS2;
    const y = Math.max(0.0, gamma) * invS2;
    // Evaluate Re[w(x + i y)] via Weideman rational expansion around i*L
    // z = x + i*y; numerator = L + i*z = (L - y) + i*x; denom = L - i*z = (L + y) - i*x
    const dRe = _FADDEEVA_L + y;
    const dIm = -x;
    const dMag2 = dRe * dRe + dIm * dIm;
    const invDRe = dRe / dMag2;
    const invDIm = -dIm / dMag2;
    // Z = (L + i*z) / (L - i*z) = ((L - y) + i*x) * (invDRe + i*invDIm)
    const nRe = _FADDEEVA_L - y;
    const nIm = x;
    const zRe = nRe * invDRe - nIm * invDIm;
    const zIm = nRe * invDIm + nIm * invDRe;

    let polyRe = 0.0;
    let polyIm = 0.0;
    for (let k = _FADDEEVA_N - 1; k >= 0; k -= 1) {
      const nextRe = polyRe * zRe - polyIm * zIm + _FADDEEVA_COEFFS[k];
      const nextIm = polyRe * zIm + polyIm * zRe;
      polyRe = nextRe;
      polyIm = nextIm;
    }
    // poly * Z? Note: expansion is sum_{n=1}^N a_n Z^{n-1}
    // Multiply by 2 / (L - i*z)^2 + (1 / sqrt(pi)) / (L - i*z)
    const invD2Re = invDRe * invDRe - invDIm * invDIm;
    const invD2Im = 2.0 * invDRe * invDIm;
    const term1Re = 2.0 * (invD2Re * polyRe - invD2Im * polyIm);
    const term2Re = (1.0 / Math.sqrt(Math.PI)) * invDRe;
    const reW = Math.max(0.0, term1Re + term2Re);
    return reW / (sigma * Math.sqrt(2.0 * Math.PI));
  }

  function normalizePeakListJS(peaksInput) {
    if (!peaksInput) return [];
    if (
      !Array.isArray(peaksInput) &&
      typeof peaksInput === "object" &&
      Array.isArray(peaksInput.positions)
    ) {
      const posArr = peaksInput.positions;
      const intArr = peaksInput.intensities || [];
      const lblArr = peaksInput.labels || [];
      if (posArr.length !== intArr.length) {
        throw new Error("Peak positions and intensities must have identical lengths.");
      }
      return posArr.map((p, idx) => ({
        position: Number(p),
        intensity: Number(intArr[idx]),
        label: lblArr[idx] != null ? String(lblArr[idx]) : "",
      }));
    }
    if (!Array.isArray(peaksInput)) {
      throw new Error("Expected peaks array or {positions, intensities}.");
    }
    return peaksInput.map((item) => {
      if (Array.isArray(item)) {
        return {
          position: Number(item[0]),
          intensity: Number(item[1] != null ? item[1] : 1.0),
          label: item[2] != null ? String(item[2]) : "",
        };
      }
      const pos =
        item.position != null
          ? item.position
          : item.two_theta != null
          ? item.two_theta
          : item.center != null
          ? item.center
          : item.x != null
          ? item.x
          : item.wavenumber != null
          ? item.wavenumber
          : item.be;
      const inten =
        item.intensity != null
          ? item.intensity
          : item.amplitude != null
          ? item.amplitude
          : item.height != null
          ? item.height
          : item.y != null
          ? item.y
          : 1.0;
      return {
        position: Number(pos),
        intensity: Number(inten),
        label: item.label != null ? String(item.label) : "",
      };
    });
  }

  function linspaceFloat64(lo, hi, nPts) {
    const n = Math.max(2, Math.round(Number(nPts)));
    const out = new Float64Array(n);
    const step = (hi - lo) / (n - 1);
    for (let i = 0; i < n; i += 1) {
      out[i] = i === n - 1 ? hi : lo + i * step;
    }
    return out;
  }

  function broadenSpectrumJS(peaksInput, optsInput) {
    const opts = Object.assign(
      {
        fwhm: 10.0,
        profile: "lorentzian",
        normalize: "height",
        nPoints: 600,
      },
      optsInput || {}
    );
    const peaks = normalizePeakListJS(peaksInput);
    const fwhm = Number(opts.fwhm);
    if (!Number.isFinite(fwhm) || fwhm <= 0.0) {
      throw new Error("FWHM must be strictly positive.");
    }
    const normMode = String(opts.normalize || "height").trim().toLowerCase();
    if (normMode !== "height" && normMode !== "area") {
      throw new Error(`Unknown normalization mode "${opts.normalize}".`);
    }
    const prof = String(opts.profile || "lorentzian").trim().toLowerCase();
    if (
      prof !== "lorentzian" &&
      prof !== "gaussian" &&
      prof !== "pseudo_voigt" &&
      prof !== "voigt"
    ) {
      throw new Error(`Unknown lineshape profile "${opts.profile}".`);
    }

    let xGrid;
    if (opts.xGrid && (Array.isArray(opts.xGrid) || ArrayBuffer.isView(opts.xGrid))) {
      xGrid = Float64Array.from(opts.xGrid, Number);
    } else {
      let xMin = opts.xMin != null ? Number(opts.xMin) : null;
      let xMax = opts.xMax != null ? Number(opts.xMax) : null;
      if (xMin == null || xMax == null) {
        if (peaks.length > 0) {
          let lo = Infinity;
          let hi = -Infinity;
          for (const pk of peaks) {
            if (pk.position < lo) lo = pk.position;
            if (pk.position > hi) hi = pk.position;
          }
          const pad = Math.max(3.0 * fwhm, 0.1 * Math.max(hi - lo, 1.0));
          if (xMin == null) xMin = lo - pad;
          if (xMax == null) xMax = hi + pad;
        } else {
          if (xMin == null) xMin = 0.0;
          if (xMax == null) xMax = 100.0;
        }
      }
      xGrid = linspaceFloat64(xMin, xMax, opts.nPoints || 600);
    }

    const yOut = new Float64Array(xGrid.length);
    if (peaks.length === 0) {
      return {
        x: Array.from(xGrid),
        y: Array.from(yOut),
        peaks,
        fwhm,
        profile: prof,
        eta: opts.eta != null ? Number(opts.eta) : 0.5,
        normalize: normMode,
      };
    }

    const gamma = 0.5 * fwhm;
    const gamma2 = gamma * gamma;
    const sigma = fwhm / (2.0 * Math.sqrt(2.0 * Math.log(2.0)));
    const invGauNorm = 1.0 / (sigma * Math.sqrt(2.0 * Math.PI));
    const hasExplicitEta = opts.eta != null && Number.isFinite(Number(opts.eta));
    const eta = hasExplicitEta ? clamp(Number(opts.eta), 0.0, 1.0) : 0.5;
    const useMix = prof === "pseudo_voigt" || (prof === "voigt" && hasExplicitEta);
    const voigt0 =
      prof === "voigt" && !useMix
        ? Math.max(voigtProfileScalarJS(0.0, sigma, gamma), 1e-12)
        : 1.0;

    for (let pIdx = 0; pIdx < peaks.length; pIdx += 1) {
      const p0 = peaks[pIdx].position;
      const amp = peaks[pIdx].intensity;
      if (amp === 0.0) continue;
      for (let i = 0; i < xGrid.length; i += 1) {
        const dx = xGrid[i] - p0;
        let shape;
        if (prof === "lorentzian") {
          shape =
            normMode === "area"
              ? (gamma / Math.PI) / (dx * dx + gamma2)
              : gamma2 / (dx * dx + gamma2);
        } else if (prof === "gaussian") {
          const g = Math.exp(-0.5 * Math.pow(dx / sigma, 2));
          shape = normMode === "area" ? g * invGauNorm : g;
        } else if (useMix) {
          const lor =
            normMode === "area"
              ? (gamma / Math.PI) / (dx * dx + gamma2)
              : gamma2 / (dx * dx + gamma2);
          const gau =
            normMode === "area"
              ? Math.exp(-0.5 * Math.pow(dx / sigma, 2)) * invGauNorm
              : Math.exp(-0.5 * Math.pow(dx / sigma, 2));
          shape = eta * lor + (1.0 - eta) * gau;
        } else {
          const vVal = voigtProfileScalarJS(dx, sigma, gamma);
          shape = normMode === "height" ? vVal / voigt0 : vVal;
        }
        yOut[i] += shape * amp;
      }
    }

    return {
      x: Array.from(xGrid),
      y: Array.from(yOut),
      peaks,
      fwhm,
      profile: prof,
      eta,
      normalize: normMode,
    };
  }

  function unwrapStructureInputJS(structInput) {
    if (!structInput || typeof structInput !== "object") {
      throw new Error("Structure object is required.");
    }
    if (structInput.current_atoms && typeof structInput.current_atoms === "object") {
      return structInput.current_atoms;
    }
    if (structInput.current && typeof structInput.current === "object" && structInput.current.symbols) {
      return structInput.current;
    }
    return structInput;
  }

  function hklRankTuple(hkl) {
    const nonNeg = (hkl[0] >= 0 ? 1 : 0) + (hkl[1] >= 0 ? 1 : 0) + (hkl[2] >= 0 ? 1 : 0);
    return [nonNeg, hkl[0], hkl[1], hkl[2]];
  }

  function compareHklRank(a, b) {
    const ra = hklRankTuple(a);
    const rb = hklRankTuple(b);
    for (let i = 0; i < 4; i += 1) {
      if (ra[i] !== rb[i]) return ra[i] - rb[i];
    }
    return 0;
  }

  function formatHklLabel(hkl) {
    if (
      hkl[0] >= 0 && hkl[0] <= 9 &&
      hkl[1] >= 0 && hkl[1] <= 9 &&
      hkl[2] >= 0 && hkl[2] <= 9
    ) {
      return `(${hkl[0]}${hkl[1]}${hkl[2]})`;
    }
    return `(${hkl[0]} ${hkl[1]} ${hkl[2]})`;
  }

  function computeXRDJS(structInput, optsInput) {
    const struct = unwrapStructureInputJS(structInput);
    const opts = Object.assign(
      {
        wavelength: CODATA2022.cu_kalpha1_angstrom,
        twoThetaRange: null,
        fwhm: 0.35,
        minIntensity: 1e-3,
        step: 0.05,
        debyeWallerB: 0.0,
        eta: 0.5,
      },
      optsInput || {}
    );
    const symbols = Array.isArray(struct.symbols) ? struct.symbols.map(cleanElementSymbolJS) : [];
    const cellRaw = struct.cell;
    if (!symbols.length || !Array.isArray(cellRaw) || cellRaw.length !== 3) {
      throw new Error(
        "Powder XRD requires a non-empty periodic structure with a nonzero unit cell."
      );
    }
    const cell = [
      [Number(cellRaw[0][0]), Number(cellRaw[0][1]), Number(cellRaw[0][2])],
      [Number(cellRaw[1][0]), Number(cellRaw[1][1]), Number(cellRaw[1][2])],
      [Number(cellRaw[2][0]), Number(cellRaw[2][1]), Number(cellRaw[2][2])],
    ];
    const vol = Math.abs(det3x3(cell));
    if (!Number.isFinite(vol) || vol < 1e-8) {
      throw new Error(
        "Powder XRD requires a non-empty periodic structure with a nonzero unit cell."
      );
    }
    const invCell = inv3x3(cell);

    let frac;
    const rawFrac = struct.frac_positions || struct.fracPositions;
    if (Array.isArray(rawFrac) && rawFrac.length === symbols.length) {
      frac = rawFrac.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]);
    } else {
      const pos = struct.positions;
      if (!Array.isArray(pos) || pos.length !== symbols.length) {
        throw new Error("Structure positions length must match symbols length.");
      }
      frac = pos.map((r) => vecMat3([Number(r[0]), Number(r[1]), Number(r[2])], invCell));
    }

    const wavelength = Number(opts.wavelength);
    const step = Number(opts.step);
    const rangeArr = opts.twoThetaRange || opts.two_theta_range || [
      opts.twoThetaMin != null ? opts.twoThetaMin : opts.thetaMin != null ? opts.thetaMin : 10.0,
      opts.twoThetaMax != null ? opts.twoThetaMax : opts.thetaMax != null ? opts.thetaMax : 90.0,
    ];
    const ttMin = Number(rangeArr[0]);
    const ttMax = Number(rangeArr[1]);
    if (
      !Number.isFinite(wavelength) ||
      wavelength <= 0.0 ||
      !Number.isFinite(step) ||
      step <= 0.0 ||
      ttMin < 0.0 ||
      ttMax <= ttMin
    ) {
      throw new Error("Invalid XRD wavelength, step, or two_theta_range bounds.");
    }
    const dwB = Number(
      opts.debyeWallerB != null
        ? opts.debyeWallerB
        : opts.debye_waller_b != null
        ? opts.debye_waller_b
        : 0.0
    );
    const minInten = Number(
      opts.minIntensity != null
        ? opts.minIntensity
        : opts.min_intensity != null
        ? opts.min_intensity
        : 1e-3
    );

    // Reciprocal basis rows: B = 2 * pi * inv(cell)^T
    const twoPi = 2.0 * Math.PI;
    const recip = [
      [twoPi * invCell[0][0], twoPi * invCell[1][0], twoPi * invCell[2][0]],
      [twoPi * invCell[0][1], twoPi * invCell[1][1], twoPi * invCell[2][1]],
      [twoPi * invCell[0][2], twoPi * invCell[1][2], twoPi * invCell[2][2]],
    ];

    const sinUpper = Math.min(0.9999, Math.sin(ttMax * 0.5 * DEG2RAD));
    const sMax = sinUpper / wavelength;
    const sinMin = Math.sin(Math.max(0.01, ttMin) * 0.5 * DEG2RAD);
    const bounds = [0, 1, 2].map(
      (k) => Math.max(1, Math.ceil(2.0 * sMax * norm3(cell[k]))) + 1
    );

    // Group sites by species with occupancy or site_species disorder weights
    const siteSp =
      struct.site_species ||
      struct.siteSpecies ||
      (struct.metadata && struct.metadata.site_species) ||
      null;
    const speciesMap = {};
    if (Array.isArray(siteSp) && siteSp.length === symbols.length) {
      for (let idx = 0; idx < siteSp.length; idx += 1) {
        const spObj = siteSp[idx] || {};
        for (const [rawS, rawW] of Object.entries(spObj)) {
          const w = Number(rawW);
          if (w > 0.0) {
            const sym = cleanElementSymbolJS(rawS);
            if (!speciesMap[sym]) speciesMap[sym] = [];
            speciesMap[sym].push([frac[idx][0], frac[idx][1], frac[idx][2], w]);
          }
        }
      }
    } else {
      const occ = Array.isArray(struct.occupancies) ? struct.occupancies : null;
      for (let idx = 0; idx < symbols.length; idx += 1) {
        const sym = symbols[idx];
        const w = occ ? Number(occ[idx]) : 1.0;
        if (w > 0.0) {
          if (!speciesMap[sym]) speciesMap[sym] = [];
          speciesMap[sym].push([frac[idx][0], frac[idx][1], frac[idx][2], w]);
        }
      }
    }
    const speciesKeys = Object.keys(speciesMap).sort();

    const entries = [];
    for (let h = -bounds[0]; h <= bounds[0]; h += 1) {
      for (let k = -bounds[1]; k <= bounds[1]; k += 1) {
        for (let l = -bounds[2]; l <= bounds[2]; l += 1) {
          if (h === 0 && k === 0 && l === 0) continue;
          const qx = h * recip[0][0] + k * recip[1][0] + l * recip[2][0];
          const qy = h * recip[0][1] + k * recip[1][1] + l * recip[2][1];
          const qz = h * recip[0][2] + k * recip[1][2] + l * recip[2][2];
          const sVal = Math.hypot(qx, qy, qz) / (4.0 * Math.PI);
          const sinTh = sVal * wavelength;
          if (sinTh < sinMin || sinTh > sinUpper) continue;

          let fRe = 0.0;
          let fIm = 0.0;
          for (let sIdx = 0; sIdx < speciesKeys.length; sIdx += 1) {
            const sym = speciesKeys[sIdx];
            const sites = speciesMap[sym];
            const fj = atomicFormFactorJS(sym, sVal, opts.cromerMannTable);
            let gRe = 0.0;
            let gIm = 0.0;
            for (let a = 0; a < sites.length; a += 1) {
              const st = sites[a];
              const phase = twoPi * (h * st[0] + k * st[1] + l * st[2]);
              gRe += st[3] * Math.cos(phase);
              gIm += st[3] * Math.sin(phase);
            }
            fRe += fj * gRe;
            fIm += fj * gIm;
          }
          if (dwB > 0.0) {
            const dw = Math.exp(-dwB * sVal * sVal);
            fRe *= dw;
            fIm *= dw;
          }
          const f2 = fRe * fRe + fIm * fIm;
          if (f2 <= 1e-14) continue;

          const twoTheta = 2.0 * (Math.asin(sinTh) * RAD2DEG);
          const theta = twoTheta * 0.5 * DEG2RAD;
          const cos2Th = Math.cos(2.0 * theta);
          const sinThVal = Math.sin(theta);
          const lp =
            (1.0 + cos2Th * cos2Th) /
            Math.max(sinThVal * sinThVal * Math.cos(theta), 1e-12);
          const rawInt = f2 * lp;
          if (rawInt > 1e-10) {
            entries.push({ tt: twoTheta, inten: rawInt, hkl: [h, k, l], s: sVal });
          }
        }
      }
    }

    entries.sort((a, b) => a.tt - b.tt);
    const grouped = [];
    for (const ent of entries) {
      if (grouped.length > 0) {
        const last = grouped[grouped.length - 1];
        const meanTt = last.ttSum / last.count;
        if (Math.abs(ent.tt - meanTt) <= 0.01) {
          last.ttSum += ent.tt;
          last.sSum += ent.s;
          last.count += 1;
          last.acc += ent.inten;
          if (compareHklRank(ent.hkl, last.repHkl) > 0) {
            last.repHkl = ent.hkl;
          }
          continue;
        }
      }
      grouped.push({
        ttSum: ent.tt,
        sSum: ent.s,
        count: 1,
        acc: ent.inten,
        repHkl: ent.hkl,
      });
    }

    let maxRaw = 1.0;
    if (grouped.length > 0) {
      maxRaw = 0.0;
      for (const g of grouped) {
        if (g.acc > maxRaw) maxRaw = g.acc;
      }
      if (maxRaw <= 0.0) maxRaw = 1.0;
    }

    const peaks = [];
    for (const g of grouped) {
      if (g.acc / maxRaw >= minInten) {
        const pos = g.ttSum / g.count;
        const sMean = g.sSum / g.count;
        const dAng = sMean > 1e-12 ? 0.5 / sMean : 0.0;
        peaks.push({
          position: pos,
          two_theta: pos,
          intensity: (100.0 * g.acc) / maxRaw,
          label: formatHklLabel(g.repHkl),
          hkl: g.repHkl.slice(),
          d_angstrom: dAng,
          multiplicity: g.count,
        });
      }
    }

    const nGrid = Math.max(2, Math.floor((ttMax + 0.5 * step - ttMin) / step) + 1);
    const xGrid = new Float64Array(nGrid);
    let actualLen = 0;
    for (let i = 0; i < nGrid; i += 1) {
      const val = ttMin + i * step;
      if (val < ttMax + 0.5 * step - 1e-12) {
        xGrid[actualLen] = val;
        actualLen += 1;
      }
    }
    const trimmedGrid = xGrid.subarray(0, actualLen);
    const fwhm = Number(opts.fwhm != null ? opts.fwhm : 0.35);
    const broad = broadenSpectrumJS(peaks, {
      xGrid: trimmedGrid,
      fwhm,
      profile: "pseudo_voigt",
      eta: opts.eta != null ? Number(opts.eta) : 0.5,
      normalize: "height",
    });

    let maxCurve = 0.0;
    for (let i = 0; i < broad.y.length; i += 1) {
      if (broad.y[i] > maxCurve) maxCurve = broad.y[i];
    }
    const yNorm =
      maxCurve > 0.0
        ? broad.y.map((v) => (100.0 * v) / maxCurve)
        : broad.y.slice();

    return {
      x: broad.x,
      y: yNorm,
      peaks,
      kind: "xrd",
      x_label: "2\u03b8 (deg)",
      y_label: "Relative Intensity (%)",
      wavelength,
      two_theta_range: [ttMin, ttMax],
      fwhm,
      formula: formatHillFormulaSimple(symbols, true),
    };
  }

  // NMR first-order splitting tree algebra matching _spectroscopy_nmr_core.py
  const NMR_WORD_MAP = Object.freeze({
    singlet: "s",
    doublet: "d",
    triplet: "t",
    quartet: "q",
    quintet: "quint",
    pentet: "quint",
    sextet: "sext",
    septet: "sept",
    heptet: "sept",
    multiplet: "m",
  });

  const NMR_CHAR_NEIGHBORS = Object.freeze({
    d: 1,
    t: 2,
    q: 3,
    p: 4,
    h: 5,
  });

  function binomComb(n, k) {
    if (k < 0 || k > n) return 0;
    if (k === 0 || k === n) return 1;
    let res = 1;
    const kk = Math.min(k, n - k);
    for (let i = 1; i <= kk; i += 1) {
      res = (res * (n - kk + i)) / i;
    }
    return Math.round(res);
  }

  function parseMultiplicityStagesJS(multiplicity, jHzInput) {
    const rawCode = String(multiplicity == null ? "s" : multiplicity)
      .trim()
      .toLowerCase();
    const code = NMR_WORD_MAP[rawCode] || rawCode;
    let jList = [];
    if (Array.isArray(jHzInput)) {
      jList = jHzInput.map(Number);
    } else if (jHzInput != null && Number.isFinite(Number(jHzInput))) {
      jList = [Number(jHzInput)];
    }
    if (code === "" || code === "s" || code === "br" || code === "brs") {
      return [];
    }
    const namedN = { quint: 4, pent: 4, sext: 5, sept: 6, hept: 6 };
    if (Object.prototype.hasOwnProperty.call(namedN, code)) {
      const j0 = jList.length > 0 ? jList[0] : 7.0;
      return j0 > 0.0 ? [[namedN[code], j0]] : [];
    }
    if (code === "m") {
      if (jList.length >= 2) {
        return jList.filter((jk) => jk > 0.0).map((jk) => [1, jk]);
      }
      const j0 = jList.length > 0 && jList[0] > 0.0 ? jList[0] : 6.5;
      return [[4, j0]];
    }
    let allCharsOk = code.length > 0;
    for (let i = 0; i < code.length; i += 1) {
      if (!Object.prototype.hasOwnProperty.call(NMR_CHAR_NEIGHBORS, code[i])) {
        allCharsOk = false;
        break;
      }
    }
    if (allCharsOk) {
      const stages = [];
      for (let idx = 0; idx < code.length; idx += 1) {
        let jVal;
        if (idx < jList.length) {
          jVal = jList[idx];
        } else if (jList.length > 0) {
          jVal = jList[jList.length - 1] * Math.pow(0.5, idx - jList.length + 1);
        } else {
          jVal = 7.0;
        }
        if (jVal > 0.0) {
          stages.push([NMR_CHAR_NEIGHBORS[code[idx]], jVal]);
        }
      }
      return stages;
    }
    throw new Error(`Unsupported NMR multiplicity "${multiplicity}".`);
  }

  function expandSingleMultipletJS(shiftPpm, integral, multiplicity, jHz, freqMHz) {
    const mhz = Number(freqMHz);
    if (!Number.isFinite(mhz) || mhz <= 0.0) {
      throw new Error("freqMHz / spectrometer_mhz must be > 0.");
    }
    const area = Number(integral == null ? 1.0 : integral);
    if (!Number.isFinite(area) || area < 0.0) {
      throw new Error("NMR integral must be non-negative.");
    }
    const stages = parseMultiplicityStagesJS(multiplicity, jHz);
    let sticks = [[Number(shiftPpm), area]];
    const treeLevels = [[Number(shiftPpm)]];
    const treeForks = [];
    for (let stgIdx = 0; stgIdx < stages.length; stgIdx += 1) {
      const [nEq, jVal] = stages[stgIdx];
      const deltaPpm = Number(jVal) / mhz;
      const denom = Math.pow(2.0, nEq);
      const nxt = [];
      const lvl = [];
      const uniqParents = Array.from(new Set(sticks.map((s) => Number(s[0].toFixed(10)))));
      for (const p0 of uniqParents) {
        const children = [];
        for (let mIdx = 0; mIdx <= nEq; mIdx += 1) {
          children.push(p0 + (mIdx - 0.5 * nEq) * deltaPpm);
        }
        treeForks.push({ stage: stgIdx, parent: p0, children });
      }
      for (const [pos0, w0] of sticks) {
        for (let mIdx = 0; mIdx <= nEq; mIdx += 1) {
          const offset = (mIdx - 0.5 * nEq) * deltaPpm;
          const wt = (w0 * binomComb(nEq, mIdx)) / denom;
          nxt.push([pos0 + offset, wt]);
          lvl.push(pos0 + offset);
        }
      }
      sticks = nxt;
      treeLevels.push(lvl);
    }
    sticks.sort((a, b) => a[0] - b[0]);
    const mergedPos = [];
    const mergedWt = [];
    for (const [pos, wt] of sticks) {
      if (mergedPos.length > 0 && Math.abs(pos - mergedPos[mergedPos.length - 1]) <= 1e-10) {
        mergedWt[mergedWt.length - 1] += wt;
      } else {
        mergedPos.push(pos);
        mergedWt.push(wt);
      }
    }
    return { positions: mergedPos, weights: mergedWt, stages, treeLevels, treeForks };
  }

  function parseOneNMRResonanceJS(entry) {
    if (typeof entry === "number") {
      return { shift: entry, integral: 1.0, multiplicity: "s", j_hz: 0.0, label: "" };
    }
    if (Array.isArray(entry)) {
      if (entry.length < 2) {
        throw new Error("NMR resonance tuple requires at least (shift, integral).");
      }
      const shift = Number(entry[0]);
      if (typeof entry[1] === "string") {
        return {
          shift,
          integral: 1.0,
          multiplicity: entry[1],
          j_hz: entry.length >= 3 ? entry[2] : 0.0,
          label: entry.length >= 4 && entry[3] != null ? String(entry[3]) : "",
        };
      }
      return {
        shift,
        integral: Number(entry[1]),
        multiplicity: entry.length >= 3 && entry[2] != null ? String(entry[2]) : "s",
        j_hz: entry.length >= 4 ? entry[3] : 0.0,
        label: entry.length >= 5 && entry[4] != null ? String(entry[4]) : "",
      };
    }
    if (entry && typeof entry === "object") {
      const shift = Number(
        entry.shift != null
          ? entry.shift
          : entry.ppm != null
          ? entry.ppm
          : entry.delta != null
          ? entry.delta
          : 0.0
      );
      const integral = Number(
        entry.integral != null
          ? entry.integral
          : entry.n_h != null
          ? entry.n_h
          : entry.protons != null
          ? entry.protons
          : 1.0
      );
      const multiplicity = String(
        entry.multiplicity != null
          ? entry.multiplicity
          : entry.mult != null
          ? entry.mult
          : "s"
      );
      const jRaw =
        entry.j_hz != null
          ? entry.j_hz
          : entry.couplings_hz != null
          ? entry.couplings_hz
          : entry.j != null
          ? entry.j
          : entry.jHz != null
          ? entry.jHz
          : 0.0;
      return {
        shift,
        integral,
        multiplicity,
        j_hz: jRaw,
        label: entry.label != null ? String(entry.label) : "",
      };
    }
    throw new Error("Invalid NMR resonance entry.");
  }

  function cumulativeTrapezoidJS(xArr, yArr) {
    const n = xArr.length;
    const out = new Float64Array(n);
    if (n < 2) return out;
    let acc = 0.0;
    for (let i = 0; i < n - 1; i += 1) {
      const dx = Math.abs(Number(xArr[i + 1]) - Number(xArr[i]));
      acc += 0.5 * (Number(yArr[i]) + Number(yArr[i + 1])) * dx;
      out[i + 1] = acc;
    }
    return out;
  }

  function expandNMRMultipletJS(multipletsInput, optsInput) {
    // Also support positional (shift_ppm, integral, multiplicity, j_hz, spectrometer_mhz)
    if (typeof multipletsInput === "number") {
      const shiftPpm = multipletsInput;
      const isOptsObj =
        optsInput && typeof optsInput === "object" && !Array.isArray(optsInput);
      if (!isOptsObj) {
        const integral = arguments.length >= 2 && arguments[1] != null ? Number(arguments[1]) : 1.0;
        const mult = arguments.length >= 3 && arguments[2] != null ? String(arguments[2]) : "s";
        const jHz = arguments.length >= 4 ? arguments[3] : null;
        const mhz = arguments.length >= 5 && arguments[4] != null ? Number(arguments[4]) : 400.0;
        const single = expandSingleMultipletJS(shiftPpm, integral, mult, jHz, mhz);
        return {
          positions: single.positions,
          weights: single.weights,
          positions_ppm: single.positions,
          stick_areas: single.weights,
          stages: single.stages,
          treeLevels: single.treeLevels,
        };
      }
    }

    const opts = Object.assign({ freqMHz: 400.0, showTms: true }, optsInput || {});
    const mhz = Number(
      opts.spectrometer_mhz != null ? opts.spectrometer_mhz : opts.freqMHz
    );
    if (!Number.isFinite(mhz) || mhz <= 0.0) {
      throw new Error("freqMHz must be > 0.");
    }
    const listRaw = Array.isArray(multipletsInput)
      ? multipletsInput
      : [multipletsInput];
    if (listRaw.length === 0 || listRaw[0] == null) {
      throw new Error("multiplets cannot be empty.");
    }
    const resonances = listRaw.map(parseOneNMRResonanceJS);
    const expanded = resonances.map((r) =>
      Object.assign(
        {},
        r,
        expandSingleMultipletJS(r.shift, r.integral, r.multiplicity, r.j_hz, mhz)
      )
    );

    const stickPos = [];
    const stickWt = [];
    const peaks = [];
    let totalProtons = 0.0;
    for (const item of expanded) {
      totalProtons += item.integral;
      for (let i = 0; i < item.positions.length; i += 1) {
        stickPos.push(item.positions[i]);
        stickWt.push(item.weights[i]);
        peaks.push({
          position: item.positions[i],
          intensity: item.weights[i],
          label: item.label,
        });
      }
    }

    const fwhmPpm =
      opts.fwhmPpm != null
        ? Number(opts.fwhmPpm)
        : opts.fwhm_ppm != null
        ? Number(opts.fwhm_ppm)
        : opts.lineWidthHz != null
        ? Number(opts.lineWidthHz) / mhz
        : 0.018;

    let loP;
    let hiP;
    if (Array.isArray(opts.ppmRange) && opts.ppmRange.length >= 2) {
      loP = Math.min(Number(opts.ppmRange[0]), Number(opts.ppmRange[1]));
      hiP = Math.max(Number(opts.ppmRange[0]), Number(opts.ppmRange[1]));
    } else if (opts.ppmMin != null && opts.ppmMax != null) {
      loP = Math.min(Number(opts.ppmMin), Number(opts.ppmMax));
      hiP = Math.max(Number(opts.ppmMin), Number(opts.ppmMax));
    } else {
      let minS = Infinity;
      let maxS = -Infinity;
      for (const p of stickPos) {
        if (p < minS) minS = p;
        if (p > maxS) maxS = p;
      }
      const pad = Math.max(0.35, 0.12 * (maxS - minS));
      loP = opts.showTms !== false ? Math.min(-0.25, minS - pad) : minS - pad;
      hiP = maxS + pad;
    }

    const rawN = Math.round((hiP - loP) / Math.max(fwhmPpm * 0.22, 1e-4));
    const nPts =
      opts.nPoints != null
        ? Number(opts.nPoints)
        : clamp(rawN, 1600, 8000);
    const ppmGrid = linspaceFloat64(loP, hiP, nPts);
    const broad = broadenSpectrumJS(
      { positions: stickPos, intensities: stickWt },
      { xGrid: ppmGrid, fwhm: fwhmPpm, profile: "lorentzian", normalize: "area" }
    );

    // Cumulative integral step trace (descending ppm, standard NMR right-to-left or high-to-low shift)
    const cumAsc = cumulativeTrapezoidJS(broad.x, broad.y);
    const totArea = cumAsc.length > 0 ? Math.max(cumAsc[cumAsc.length - 1], 1e-12) : 1.0;
    // In NMR delta decreases left-to-right (hiP -> loP), so step integral climbs from hiP down to loP:
    const integralProtons = new Array(cumAsc.length);
    for (let i = 0; i < cumAsc.length; i += 1) {
      integralProtons[i] = ((totArea - cumAsc[i]) / totArea) * Math.max(totalProtons, 1.0);
    }

    return {
      x: broad.x,
      y: broad.y,
      integral: integralProtons,
      total_protons: totalProtons,
      sticks: peaks,
      positions_ppm: expanded.length === 1 ? expanded[0].positions : stickPos,
      stick_areas: expanded.length === 1 ? expanded[0].weights : stickWt,
      multiplets: expanded,
      ppm_range: [loP, hiP],
      freq_mhz: mhz,
      fwhm_ppm: fwhmPpm,
      invert_x: true,
    };
  }

  // XPS iterative Shirley background & Voigt component deconvolution
  function evaluateOneXPSComponentJS(beAsc, comp, defaultFwhm, orderIdx) {
    if (Array.isArray(comp)) {
      if (comp.length === 2 && typeof comp[0] === "string" && Array.isArray(comp[1])) {
        const yOrdered = orderIdx.map((idx) => Number(comp[1][idx]));
        let maxIdx = 0;
        for (let i = 1; i < yOrdered.length; i += 1) {
          if (yOrdered[i] > yOrdered[maxIdx]) maxIdx = i;
        }
        return [{ label: comp[0], center: beAsc[maxIdx], y: yOrdered }];
      }
      let lbl;
      let cBe;
      let amp;
      let wFwhm = defaultFwhm;
      if (typeof comp[0] === "string" && comp.length >= 3) {
        lbl = comp[0];
        cBe = Number(comp[1]);
        amp = Number(comp[2]);
        if (comp.length >= 4) wFwhm = Number(comp[3]);
      } else if (comp.length >= 2) {
        cBe = Number(comp[0]);
        amp = Number(comp[1]);
        if (comp.length === 3 && typeof comp[2] === "string") {
          lbl = comp[2];
        } else {
          if (comp.length >= 3) wFwhm = Number(comp[2]);
          lbl = comp.length >= 4 ? String(comp[3]) : `${cBe.toFixed(1)} eV`;
        }
      } else {
        throw new Error("Invalid XPS component tuple.");
      }
      const br = broadenSpectrumJS([{ position: cBe, intensity: amp }], {
        xGrid: beAsc,
        fwhm: wFwhm,
        profile: "pseudo_voigt",
        normalize: "height",
      });
      return [{ label: lbl, center: cBe, y: br.y }];
    }
    if (comp && typeof comp === "object") {
      const cRaw =
        comp.center != null
          ? comp.center
          : comp.position != null
          ? comp.position
          : comp.be != null
          ? comp.be
          : comp.binding_energy;
      const cBe = Number(cRaw == null ? 0.0 : cRaw);
      let amp;
      let normMode = "height";
      if (comp.area != null && comp.amplitude == null && comp.height == null) {
        amp = Number(comp.area);
        normMode = "area";
      } else {
        amp = Number(
          comp.amplitude != null
            ? comp.amplitude
            : comp.height != null
            ? comp.height
            : comp.intensity != null
            ? comp.intensity
            : 1.0
        );
      }
      const wFwhm = Number(comp.fwhm != null ? comp.fwhm : defaultFwhm);
      const prof = String(comp.profile || "pseudo_voigt");
      const lbl = String(comp.label != null ? comp.label : `${cBe.toFixed(1)} eV`);
      const br1 = broadenSpectrumJS([{ position: cBe, intensity: amp }], {
        xGrid: beAsc,
        fwhm: wFwhm,
        profile: prof,
        eta: comp.eta,
        normalize: normMode,
      });
      const out = [{ label: lbl, center: cBe, y: br1.y }];
      if (comp.splitting != null || comp.delta_be != null) {
        const split = Number(comp.splitting != null ? comp.splitting : comp.delta_be);
        const ratio = Number(comp.branching_ratio != null ? comp.branching_ratio : 0.5);
        const lbl2 = String(comp.doublet_label != null ? comp.doublet_label : `${lbl} (SO)`);
        const br2 = broadenSpectrumJS([{ position: cBe + split, intensity: amp * ratio }], {
          xGrid: beAsc,
          fwhm: wFwhm,
          profile: prof,
          eta: comp.eta,
          normalize: normMode,
        });
        out.push({ label: lbl2, center: cBe + split, y: br2.y });
      }
      return out;
    }
    throw new Error("Unsupported XPS component specification.");
  }

  function computeShirleyBackgroundJS(bindingEnergy, counts, optsInput) {
    const opts = Object.assign({ tol: 1e-7, maxIter: 80, fwhm: 1.2 }, optsInput || {});
    if (
      !bindingEnergy ||
      !counts ||
      bindingEnergy.length !== counts.length ||
      bindingEnergy.length < 2
    ) {
      throw new Error(
        "Shirley background requires matching 1D arrays with >= 2 points."
      );
    }
    const n = bindingEnergy.length;
    const order = Array.from({ length: n }, (_, i) => i).sort(
      (a, b) => Number(bindingEnergy[a]) - Number(bindingEnergy[b])
    );
    const eAsc = new Float64Array(n);
    const yAsc = new Float64Array(n);
    let yMin = Infinity;
    let yMax = -Infinity;
    for (let i = 0; i < n; i += 1) {
      eAsc[i] = Number(bindingEnergy[order[i]]);
      yAsc[i] = Number(counts[order[i]]);
      if (yAsc[i] < yMin) yMin = yAsc[i];
      if (yAsc[i] > yMax) yMax = yAsc[i];
    }

    const iLow = yAsc[0];
    const iHigh = yAsc[n - 1];
    const spanE = Math.max(eAsc[n - 1] - eAsc[0], 1e-12);
    let bCur = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      bCur[i] = iLow + (iHigh - iLow) * ((eAsc[i] - eAsc[0]) / spanE);
    }

    const tol = Number(opts.tol != null ? opts.tol : 1e-7);
    const maxIter = Math.max(1, Math.round(Number(opts.maxIter != null ? opts.maxIter : 80)));
    const convThresh = tol * Math.max(yMax - yMin, 1.0);
    const net = new Float64Array(n);
    let iterations = 0;
    let converged = false;

    for (let it = 0; it < maxIter; it += 1) {
      iterations = it + 1;
      for (let i = 0; i < n; i += 1) {
        net[i] = Math.max(yAsc[i] - bCur[i], 0.0);
      }
      const cumArea = cumulativeTrapezoidJS(eAsc, net);
      const totArea = cumArea[n - 1];
      if (totArea <= 1e-12) {
        converged = true;
        break;
      }
      const bNext = new Float64Array(n);
      let maxDiff = 0.0;
      for (let i = 0; i < n; i += 1) {
        const bTarget = iLow + (iHigh - iLow) * (cumArea[i] / totArea);
        bNext[i] = 0.65 * bTarget + 0.35 * bCur[i];
      }
      bNext[0] = iLow;
      bNext[n - 1] = iHigh;
      for (let i = 0; i < n; i += 1) {
        const d = Math.abs(bNext[i] - bCur[i]);
        if (d > maxDiff) maxDiff = d;
      }
      bCur = bNext;
      if (maxDiff <= convThresh) {
        converged = true;
        break;
      }
    }

    const compAscList = [];
    if (Array.isArray(opts.components) && opts.components.length > 0) {
      const defFwhm = Number(opts.fwhm != null ? opts.fwhm : 1.2);
      for (const comp of opts.components) {
        compAscList.push(...evaluateOneXPSComponentJS(eAsc, comp, defFwhm, order));
      }
    }

    const envAsc = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      if (compAscList.length > 0) {
        let sumC = bCur[i];
        for (const c of compAscList) sumC += c.y[i];
        envAsc[i] = sumC;
      } else {
        envAsc[i] = yAsc[i];
      }
    }

    const invOrder = new Int32Array(n);
    for (let i = 0; i < n; i += 1) {
      invOrder[order[i]] = i;
    }

    const bgOut = new Array(n);
    const netOut = new Array(n);
    const envOut = new Array(n);
    const residOut = new Array(n);
    const beOut = new Array(n);
    const countsOut = new Array(n);
    for (let origIdx = 0; origIdx < n; origIdx += 1) {
      const k = invOrder[origIdx];
      beOut[origIdx] = eAsc[k];
      countsOut[origIdx] = yAsc[k];
      bgOut[origIdx] = bCur[k];
      netOut[origIdx] = Math.max(yAsc[k] - bCur[k], 0.0);
      envOut[origIdx] = envAsc[k];
      residOut[origIdx] = yAsc[k] - envAsc[k];
    }

    const componentsOut = compAscList.map((c) => {
      const yOrig = new Array(n);
      const yOnBg = new Array(n);
      for (let origIdx = 0; origIdx < n; origIdx += 1) {
        const k = invOrder[origIdx];
        yOrig[origIdx] = c.y[k];
        yOnBg[origIdx] = bCur[k] + c.y[k];
      }
      return {
        label: c.label,
        center: c.center,
        y: yOrig,
        y_with_background: yOnBg,
      };
    });

    return {
      bindingEnergy: beOut,
      binding_energy: beOut,
      counts: countsOut,
      background: bgOut,
      net: netOut,
      components: componentsOut,
      envelope: envOut,
      residual: residOut,
      converged,
      iterations,
    };
  }

  // 3rd-order Birch-Murnaghan EOS solver matching core/wulff.py 1:1
  function birchMurnaghanEnergyScalar(v, e0, v0, b0EvA3, b0Prime) {
    const eta = Math.pow(v0 / v, 2.0 / 3.0);
    const f2 = eta - 1.0;
    return (
      e0 +
      ((9.0 * v0 * b0EvA3) / 16.0) *
        (f2 * f2 * f2 * b0Prime + f2 * f2 * (6.0 - 4.0 * eta))
    );
  }

  function birchMurnaghanEnergyJS(volumes, e0, v0, b0EvA3, b0Prime) {
    const bp = b0Prime == null ? 4.0 : Number(b0Prime);
    if (typeof volumes === "number") {
      return birchMurnaghanEnergyScalar(volumes, Number(e0), Number(v0), Number(b0EvA3), bp);
    }
    return Array.from(volumes, (v) =>
      birchMurnaghanEnergyScalar(Number(v), Number(e0), Number(v0), Number(b0EvA3), bp)
    );
  }

  function birchMurnaghanPressureJS(volumes, v0, b0EvA3, b0Prime, unit) {
    const bp = b0Prime == null ? 4.0 : Number(b0Prime);
    const scale =
      String(unit || "GPa").trim().toLowerCase() === "gpa"
        ? CODATA2022.ev_per_a3_to_gpa
        : 1.0;
    const evalOne = (v) => {
      const ratio = Number(v0) / Number(v);
      const eta = Math.pow(ratio, 2.0 / 3.0);
      const pEv =
        1.5 *
        Number(b0EvA3) *
        (Math.pow(ratio, 7.0 / 3.0) - Math.pow(ratio, 5.0 / 3.0)) *
        (1.0 + 0.75 * (bp - 4.0) * (eta - 1.0));
      return pEv * scale;
    };
    if (typeof volumes === "number") return evalOne(volumes);
    return Array.from(volumes, evalOne);
  }

  function solveLinearSystemJS(matIn, rhsIn) {
    const n = rhsIn.length;
    const a = matIn.map((row) => Float64Array.from(row));
    const b = Float64Array.from(rhsIn);
    for (let col = 0; col < n; col += 1) {
      let pivot = col;
      let maxAbs = Math.abs(a[col][col]);
      for (let row = col + 1; row < n; row += 1) {
        const v = Math.abs(a[row][col]);
        if (v > maxAbs) {
          maxAbs = v;
          pivot = row;
        }
      }
      if (maxAbs < 1e-18) return null;
      if (pivot !== col) {
        const tmpRow = a[col];
        a[col] = a[pivot];
        a[pivot] = tmpRow;
        const tmpB = b[col];
        b[col] = b[pivot];
        b[pivot] = tmpB;
      }
      const diag = a[col][col];
      for (let row = col + 1; row < n; row += 1) {
        const factor = a[row][col] / diag;
        b[row] -= factor * b[col];
        for (let k = col; k < n; k += 1) {
          a[row][k] -= factor * a[col][k];
        }
      }
    }
    const x = new Float64Array(n);
    for (let row = n - 1; row >= 0; row -= 1) {
      let sum = b[row];
      for (let k = row + 1; k < n; k += 1) {
        sum -= a[row][k] * x[k];
      }
      x[row] = sum / a[row][row];
    }
    return x;
  }

  function invertSymmetric4x4JS(mat) {
    const invCols = [];
    for (let col = 0; col < 4; col += 1) {
      const rhs = [0, 0, 0, 0];
      rhs[col] = 1.0;
      const sol = solveLinearSystemJS(mat, rhs);
      if (!sol) return null;
      invCols.push(sol);
    }
    const out = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    for (let r = 0; r < 4; r += 1) {
      for (let c = 0; c < 4; c += 1) {
        out[r][c] = invCols[c][r];
      }
    }
    return out;
  }

  function ols3BasisJS(b0, b1, b2, y) {
    const basis = [b0, b1, b2];
    const ata = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    const aty = [0, 0, 0];
    for (let i = 0; i < y.length; i += 1) {
      for (let r = 0; r < 3; r += 1) {
        aty[r] += basis[r][i] * y[i];
        for (let c = 0; c < 3; c += 1) {
          ata[r][c] += basis[r][i] * basis[c][i];
        }
      }
    }
    return solveLinearSystemJS(ata, aty);
  }

  function initialEosGuessJS(vs, es, vMin, vMax) {
    let minIdx = 0;
    for (let i = 1; i < es.length; i += 1) {
      if (es[i] < es[minIdx]) minIdx = i;
    }
    let v0G = vs[minIdx];
    let e0G = es[minIdx];
    let b0G = 0.5;
    let bpG = 4.0;

    // Centered quadratic fit E(V) = q2*(V-Vm)^2 + q1*(V-Vm) + q0
    const vMid = 0.5 * (vMin + vMax);
    const dv2 = new Float64Array(vs.length);
    const dv1 = new Float64Array(vs.length);
    const ones = new Float64Array(vs.length);
    for (let i = 0; i < vs.length; i += 1) {
      const d = vs[i] - vMid;
      dv2[i] = d * d;
      dv1[i] = d;
      ones[i] = 1.0;
    }
    const qSol = ols3BasisJS(dv2, dv1, ones, es);
    if (qSol && qSol[0] > 1e-12) {
      const vOpt = vMid - qSol[1] / (2.0 * qSol[0]);
      v0G = clamp(vOpt, 0.65 * vMin, 1.45 * vMax);
      b0G = clamp(2.0 * qSol[0] * v0G, 1e-4, 25.0);
      const d0 = v0G - vMid;
      e0G = qSol[0] * d0 * d0 + qSol[1] * d0 + qSol[2];
    }

    // Eulerian-strain OLS matching core/wulff.py:_initial_eos_guess
    const fe2 = new Float64Array(vs.length);
    const fe3 = new Float64Array(vs.length);
    for (let i = 0; i < vs.length; i += 1) {
      const fe = 0.5 * (Math.pow(v0G / vs[i], 2.0 / 3.0) - 1.0);
      fe2[i] = fe * fe;
      fe3[i] = fe * fe * fe;
    }
    const cOls = ols3BasisJS(ones, fe2, fe3, es);
    if (cOls && cOls[1] > 1e-9) {
      e0G = cOls[0];
      b0G = clamp((2.0 * cOls[1]) / (9.0 * v0G), 1e-4, 25.0);
      bpG = clamp(4.0 + cOls[2] / cOls[1], 0.5, 12.0);
    }

    return [
      e0G,
      clamp(v0G, 0.55 * vMin, 1.9 * vMax),
      clamp(b0G, 1e-5, 25.0),
      clamp(bpG, -1.5, 20.0),
    ];
  }

  function eosResidualAndJacobianJS(vs, es, p) {
    const e0 = p[0];
    const v0 = p[1];
    const b0 = p[2];
    const bp = p[3];
    const n = vs.length;
    const r = new Float64Array(n);
    const J = new Array(n);
    let cost = 0.0;
    for (let i = 0; i < n; i += 1) {
      const v = vs[i];
      const eta = Math.pow(v0 / v, 2.0 / 3.0);
      const f2 = eta - 1.0;
      const bracket = f2 * f2 * f2 * bp + f2 * f2 * (6.0 - 4.0 * eta);
      const pred = e0 + ((9.0 * v0 * b0) / 16.0) * bracket;
      const ri = pred - es[i];
      r[i] = ri;
      cost += ri * ri;

      const dEdE0 = 1.0;
      const dBracketDEta = f2 * (3.0 * f2 * bp + 16.0 - 12.0 * eta);
      const dEdV0 =
        ((9.0 * b0) / 16.0) * (bracket + (2.0 / 3.0) * eta * dBracketDEta);
      const dEdB0 = ((9.0 * v0) / 16.0) * bracket;
      const dEdBp = ((9.0 * v0 * b0) / 16.0) * f2 * f2 * f2;
      J[i] = [dEdE0, dEdV0, dEdB0, dEdBp];
    }
    return { r, J, cost };
  }

  function fitBirchMurnaghanJS(volumes, energies, optsInput) {
    const opts = Object.assign(
      { energyBasis: "cell", allowExtrapolation: true, nFitPoints: 160 },
      optsInput || {}
    );
    if (
      !volumes ||
      !energies ||
      volumes.length !== energies.length ||
      volumes.length < 4
    ) {
      throw new Error(
        "Birch-Murnaghan fit requires >= 4 matching 1D E(V) points."
      );
    }
    const n = volumes.length;
    const vs = new Float64Array(n);
    const es = new Float64Array(n);
    let vMin = Infinity;
    let vMax = -Infinity;
    for (let i = 0; i < n; i += 1) {
      vs[i] = Number(volumes[i]);
      es[i] = Number(energies[i]);
      if (!Number.isFinite(vs[i]) || !Number.isFinite(es[i]) || vs[i] <= 0.0) {
        throw new Error(
          "Birch-Murnaghan fit requires distinct finite positive volumes."
        );
      }
      if (vs[i] < vMin) vMin = vs[i];
      if (vs[i] > vMax) vMax = vs[i];
    }
    if (vMax - vMin < 1e-9) {
      throw new Error(
        "Birch-Murnaghan fit requires distinct finite positive volumes."
      );
    }

    const loBounds = [-Infinity, 0.4 * vMin, 1e-6, -2.0];
    const hiBounds = [Infinity, 2.5 * vMax, 50.0, 25.0];
    let p = initialEosGuessJS(vs, es, vMin, vMax);
    for (let k = 0; k < 4; k += 1) {
      p[k] = clamp(p[k], loBounds[k], hiBounds[k]);
    }

    // Damped Levenberg-Marquardt nonlinear least squares
    let lambda = 1e-4;
    let state = eosResidualAndJacobianJS(vs, es, p);
    for (let iter = 0; iter < 250; iter += 1) {
      const jtj = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
      ];
      const jtr = [0, 0, 0, 0];
      for (let i = 0; i < n; i += 1) {
        const ji = state.J[i];
        const ri = state.r[i];
        for (let a = 0; a < 4; a += 1) {
          jtr[a] += ji[a] * ri;
          for (let b = 0; b < 4; b += 1) {
            jtj[a][b] += ji[a] * ji[b];
          }
        }
      }
      let gradNorm = 0.0;
      for (let a = 0; a < 4; a += 1) {
        gradNorm = Math.max(gradNorm, Math.abs(jtr[a]));
      }
      if (gradNorm < 1e-14) break;

      let accepted = false;
      for (let sub = 0; sub < 14; sub += 1) {
        const damped = jtj.map((row, a) => {
          const copy = row.slice();
          copy[a] += lambda * Math.max(row[a], 1e-8);
          return copy;
        });
        const negJtr = [-jtr[0], -jtr[1], -jtr[2], -jtr[3]];
        const step = solveLinearSystemJS(damped, negJtr);
        if (!step) {
          lambda *= 10.0;
          continue;
        }
        const cand = [
          clamp(p[0] + step[0], loBounds[0], hiBounds[0]),
          clamp(p[1] + step[1], loBounds[1], hiBounds[1]),
          clamp(p[2] + step[2], loBounds[2], hiBounds[2]),
          clamp(p[3] + step[3], loBounds[3], hiBounds[3]),
        ];
        const candState = eosResidualAndJacobianJS(vs, es, cand);
        if (candState.cost <= state.cost + 1e-16) {
          const relStep = Math.hypot(
            cand[0] - p[0],
            cand[1] - p[1],
            cand[2] - p[2],
            cand[3] - p[3]
          );
          const costDiff = Math.abs(state.cost - candState.cost);
          p = cand;
          state = candState;
          lambda = Math.max(1e-11, lambda * 0.3);
          accepted = true;
          if (relStep < 1e-13 && costDiff <= 1e-24) {
            iter = 9999;
          }
          break;
        }
        lambda *= 6.0;
      }
      if (!accepted && lambda > 1e12) break;
    }

    const e0F = p[0];
    const v0F = p[1];
    const b0EvA3 = p[2];
    const bpF = p[3];
    const b0Gpa = b0EvA3 * CODATA2022.ev_per_a3_to_gpa;
    const spansMin = vMin < v0F && v0F < vMax;
    const allowExtrap =
      opts.allow_extrapolation != null
        ? Boolean(opts.allow_extrapolation)
        : Boolean(opts.allowExtrapolation);
    if (!spansMin && !allowExtrap) {
      throw new Error(
        `Fitted equilibrium volume v0=${v0F.toFixed(3)} A^3 lies outside input volume interval.`
      );
    }

    const ssRes = state.cost;
    const rmse = Math.sqrt(ssRes / n);
    let eMean = 0.0;
    for (let i = 0; i < n; i += 1) eMean += es[i];
    eMean /= n;
    let ssTot = 0.0;
    for (let i = 0; i < n; i += 1) {
      const d = es[i] - eMean;
      ssTot += d * d;
    }
    const rSq =
      ssTot > 1e-30 ? 1.0 - ssRes / ssTot : ssRes <= 1e-30 ? 1.0 : 0.0;

    // 1-sigma parameter standard errors from pcov = inv(J^T J) * ssRes / (n - 4)
    let e0Err = null;
    let v0Err = null;
    let b0GpaErr = null;
    let bpErr = null;
    if (n > 4) {
      const jtjFinal = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
      ];
      for (let i = 0; i < n; i += 1) {
        const ji = state.J[i];
        for (let a = 0; a < 4; a += 1) {
          for (let b = 0; b < 4; b += 1) {
            jtjFinal[a][b] += ji[a] * ji[b];
          }
        }
      }
      const invJtj = invertSymmetric4x4JS(jtjFinal);
      if (invJtj) {
        const s2 = ssRes / (n - 4);
        const stdOf = (idx) => {
          const v = invJtj[idx][idx] * s2;
          return Number.isFinite(v) && v >= 0.0 ? Math.sqrt(v) : null;
        };
        e0Err = stdOf(0);
        v0Err = stdOf(1);
        const b0EvErr = stdOf(2);
        b0GpaErr = b0EvErr != null ? b0EvErr * CODATA2022.ev_per_a3_to_gpa : null;
        bpErr = stdOf(3);
      }
    }

    const vFit = Array.from(linspaceFloat64(vMin, vMax, opts.nFitPoints || 160));
    const eFit = birchMurnaghanEnergyJS(vFit, e0F, v0F, b0EvA3, bpF);
    const basisRaw = String(opts.energy_basis || opts.energyBasis || "cell")
      .trim()
      .toLowerCase();

    return {
      e0: e0F,
      v0: v0F,
      b0_ev_a3: b0EvA3,
      b0EvA3,
      b0_gpa: b0Gpa,
      b0Gpa,
      b0_prime: bpF,
      b0Prime: bpF,
      rms_residual: rmse,
      rmse_ev: rmse,
      r_squared: rSq,
      e0_err: e0Err,
      v0_err: v0Err,
      b0_gpa_err: b0GpaErr,
      bp_err: bpErr,
      spans_minimum: spansMin,
      fit_status: spansMin ? "ok" : "extrapolated",
      energy_basis: basisRaw,
      v_fit: vFit,
      e_fit: eFit,
    };
  }

  // Domain helpers for Hull, Defects, Tafel, dQ/dV
  function computeLowerHull2DJS(compositions, energies) {
    const n = compositions.length;
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => {
      const dx = Number(compositions[a]) - Number(compositions[b]);
      return Math.abs(dx) > 1e-12 ? dx : Number(energies[a]) - Number(energies[b]);
    });
    const uniq = [];
    for (const idx of order) {
      if (
        uniq.length > 0 &&
        Math.abs(Number(compositions[idx]) - Number(compositions[uniq[uniq.length - 1]])) <= 1e-9
      ) {
        if (Number(energies[idx]) < Number(energies[uniq[uniq.length - 1]])) {
          uniq[uniq.length - 1] = idx;
        }
      } else {
        uniq.push(idx);
      }
    }
    if (uniq.length <= 2) return uniq;
    const lower = [];
    for (const idx of uniq) {
      const x2 = Number(compositions[idx]);
      const y2 = Number(energies[idx]);
      while (lower.length >= 2) {
        const i0 = lower[lower.length - 2];
        const i1 = lower[lower.length - 1];
        const x0 = Number(compositions[i0]);
        const y0 = Number(energies[i0]);
        const x1 = Number(compositions[i1]);
        const y1 = Number(energies[i1]);
        const cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (cross <= 1e-12) lower.pop();
        else break;
      }
      lower.push(idx);
    }
    return lower;
  }

  function computeDefectEnvelopeJS(states, eLo, eHi) {
    const cand = states.map((s) => [Math.round(Number(s[0])), Number(s[1])]);
    const bps = [eLo, eHi];
    for (let i = 0; i < cand.length; i += 1) {
      for (let j = i + 1; j < cand.length; j += 1) {
        if (cand[i][0] !== cand[j][0]) {
          const xInt = -(cand[i][1] - cand[j][1]) / (cand[i][0] - cand[j][0]);
          if (eLo < xInt && xInt < eHi) bps.push(xInt);
        }
      }
    }
    bps.sort((a, b) => a - b);
    const uniq = [];
    for (const bp of bps) {
      if (!uniq.length || bp - uniq[uniq.length - 1] > 1e-8) uniq.push(bp);
    }
    const segs = [];
    for (let k = 0; k < uniq.length - 1; k += 1) {
      const x0 = uniq[k];
      const x1 = uniq[k + 1];
      const mid = 0.5 * (x0 + x1);
      let bestE = Infinity;
      let winQ = cand[0][0];
      let winE0 = cand[0][1];
      for (const [qc, ec] of cand) {
        const val = ec + qc * mid;
        if (val < bestE - 1e-12 || (Math.abs(val - bestE) <= 1e-12 && qc > winQ)) {
          bestE = val;
          winQ = qc;
          winE0 = ec;
        }
      }
      if (
        segs.length > 0 &&
        segs[segs.length - 1][2] === winQ &&
        Math.abs(segs[segs.length - 1][3] - winE0) < 1e-8
      ) {
        segs[segs.length - 1][1] = x1;
      } else {
        segs.push([x0, x1, winQ, winE0]);
      }
    }
    const curve = [[segs[0][0], segs[0][3] + segs[0][2] * segs[0][0]]];
    const transitions = [];
    for (let k = 0; k < segs.length; k += 1) {
      const [, xEnd, qVal, e0Val] = segs[k];
      const yEnd = e0Val + qVal * xEnd;
      curve.push([xEnd, yEnd]);
      if (k + 1 < segs.length) {
        transitions.push({
          x: xEnd,
          y: yEnd,
          q1: qVal,
          q2: segs[k + 1][2],
          label: `(${qVal === 0 ? "0" : qVal > 0 ? `+${qVal}` : qVal}/${
            segs[k + 1][2] === 0
              ? "0"
              : segs[k + 1][2] > 0
              ? `+${segs[k + 1][2]}`
              : segs[k + 1][2]
          })`,
        });
      }
    }
    return { curve, transitions };
  }

  function computeDqDvJS(voltage, capacity, smoothWindow) {
    const pairs = [];
    for (let i = 0; i < voltage.length; i += 1) {
      pairs.push([Number(voltage[i]), Number(capacity[i])]);
    }
    pairs.sort((a, b) => a[0] - b[0]);
    const vOut = [pairs[0][0]];
    const qOut = [pairs[0][1]];
    const counts = [1];
    const span = Math.max(pairs[pairs.length - 1][0] - pairs[0][0], 1.0);
    const tol = 1e-9 * span;
    for (let i = 1; i < pairs.length; i += 1) {
      const [vk, qk] = pairs[i];
      if (vk - vOut[vOut.length - 1] <= tol) {
        const np = counts[counts.length - 1];
        vOut[vOut.length - 1] = (vOut[vOut.length - 1] * np + vk) / (np + 1);
        qOut[qOut.length - 1] = (qOut[qOut.length - 1] * np + qk) / (np + 1);
        counts[counts.length - 1] = np + 1;
      } else {
        vOut.push(vk);
        qOut.push(qk);
        counts.push(1);
      }
    }
    const n = vOut.length;
    const raw = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      if (i === 0) {
        raw[i] = (qOut[1] - qOut[0]) / Math.max(vOut[1] - vOut[0], 1e-12);
      } else if (i === n - 1) {
        raw[i] = (qOut[n - 1] - qOut[n - 2]) / Math.max(vOut[n - 1] - vOut[n - 2], 1e-12);
      } else {
        const h1 = vOut[i] - vOut[i - 1];
        const h2 = vOut[i + 1] - vOut[i];
        raw[i] =
          (h2 / (h1 * (h1 + h2))) * (qOut[i] - qOut[i - 1]) +
          (h1 / (h2 * (h1 + h2))) * (qOut[i + 1] - qOut[i]);
      }
    }
    let win = Math.round(Number(smoothWindow == null ? 5 : smoothWindow));
    if (win <= 1 || n < 3) {
      return { v: vOut, dqdv: Array.from(raw) };
    }
    if (win % 2 === 0) win += 1;
    win = Math.min(win, n % 2 === 1 ? n : n - 1);
    if (win <= 1) return { v: vOut, dqdv: Array.from(raw) };
    const half = Math.floor(win / 2);
    const sigma = Math.max(0.30 * (win - 1), 0.65);
    const kernel = new Float64Array(win);
    let kSum = 0.0;
    for (let k = -half; k <= half; k += 1) {
      const kv = Math.exp(-0.5 * Math.pow(k / sigma, 2));
      kernel[k + half] = kv;
      kSum += kv;
    }
    const smooth = new Array(n);
    for (let i = 0; i < n; i += 1) {
      let acc = 0.0;
      for (let k = -half; k <= half; k += 1) {
        let idx = i + k;
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
        idx = clamp(idx, 0, n - 1);
        acc += raw[idx] * (kernel[k + half] / kSum);
      }
      smooth[i] = acc;
    }
    return { v: vOut, dqdv: smooth };
  }

  // Trajectory metrics: periodic MIC unwrapping + 3x3 Kabsch SVD RMSD + reaction coord
  function minimumImageDispJS(disp, cell, pbc) {
    if (!cell || !Array.isArray(cell)) return disp.slice();
    const invC = inv3x3(cell);
    const df = vecMat3(disp, invC);
    const p0 = !pbc || pbc[0] !== false;
    const p1 = !pbc || pbc[1] !== false;
    const p2 = !pbc || pbc[2] !== false;
    let best = [
      (p0 ? df[0] - Math.round(df[0]) : df[0]) * cell[0][0] +
        (p1 ? df[1] - Math.round(df[1]) : df[1]) * cell[1][0] +
        (p2 ? df[2] - Math.round(df[2]) : df[2]) * cell[2][0],
      (p0 ? df[0] - Math.round(df[0]) : df[0]) * cell[0][1] +
        (p1 ? df[1] - Math.round(df[1]) : df[1]) * cell[1][1] +
        (p2 ? df[2] - Math.round(df[2]) : df[2]) * cell[2][1],
      (p0 ? df[0] - Math.round(df[0]) : df[0]) * cell[0][2] +
        (p1 ? df[1] - Math.round(df[1]) : df[1]) * cell[1][2] +
        (p2 ? df[2] - Math.round(df[2]) : df[2]) * cell[2][2],
    ];
    let bestNorm2 = dot3(best, best);
    const s0 = p0 ? [-1, 0, 1] : [0];
    const s1 = p1 ? [-1, 0, 1] : [0];
    const s2 = p2 ? [-1, 0, 1] : [0];
    const fBase = [
      p0 ? df[0] - Math.round(df[0]) : df[0],
      p1 ? df[1] - Math.round(df[1]) : df[1],
      p2 ? df[2] - Math.round(df[2]) : df[2],
    ];
    for (const i of s0) {
      for (const j of s1) {
        for (const k of s2) {
          if (i === 0 && j === 0 && k === 0) continue;
          const fa = fBase[0] + i;
          const fb = fBase[1] + j;
          const fc = fBase[2] + k;
          const cand = [
            fa * cell[0][0] + fb * cell[1][0] + fc * cell[2][0],
            fa * cell[0][1] + fb * cell[1][1] + fc * cell[2][1],
            fa * cell[0][2] + fb * cell[1][2] + fc * cell[2][2],
          ];
          const n2 = dot3(cand, cand);
          if (n2 < bestNorm2 - 1e-14) {
            bestNorm2 = n2;
            best = cand;
          }
        }
      }
    }
    return best;
  }

  function jacobiSymmetricEigen3x3(symMat) {
    const a = [
      [symMat[0][0], symMat[0][1], symMat[0][2]],
      [symMat[1][0], symMat[1][1], symMat[1][2]],
      [symMat[2][0], symMat[2][1], symMat[2][2]],
    ];
    const v = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    const pairs = [
      [0, 1],
      [0, 2],
      [1, 2],
    ];
    for (let sweep = 0; sweep < 25; sweep += 1) {
      const off = Math.abs(a[0][1]) + Math.abs(a[0][2]) + Math.abs(a[1][2]);
      if (off < 1e-15) break;
      for (const [p, q] of pairs) {
        const apq = a[p][q];
        if (Math.abs(apq) < 1e-16) continue;
        const tau = (a[q][q] - a[p][p]) / (2.0 * apq);
        const t =
          tau >= 0.0
            ? 1.0 / (tau + Math.hypot(1.0, tau))
            : -1.0 / (-tau + Math.hypot(1.0, tau));
        const c = 1.0 / Math.hypot(1.0, t);
        const s = t * c;
        const app = a[p][p];
        const aqq = a[q][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for (let r = 0; r < 3; r += 1) {
          if (r !== p && r !== q) {
            const arp = a[r][p];
            const arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
          }
          const vrp = v[r][p];
          const vrq = v[r][q];
          v[r][p] = c * vrp - s * vrq;
          v[r][q] = s * vrp + c * vrq;
        }
      }
    }
    const order = [0, 1, 2].sort((i, j) => a[j][j] - a[i][i]);
    const evals = order.map((idx) => Math.max(0.0, a[idx][idx]));
    const evecs = [0, 1, 2].map((colIdx) => {
      const src = order[colIdx];
      return [v[0][src], v[1][src], v[2][src]];
    });
    // Ensure det(V) = +1
    const c01 = cross3(evecs[0], evecs[1]);
    if (dot3(c01, evecs[2]) < 0.0) {
      evecs[2] = [-evecs[2][0], -evecs[2][1], -evecs[2][2]];
    }
    return { evals, cols: evecs };
  }

  function kabschAlignedRmsd3D(curCentered, refCentered) {
    const n = curCentered.length;
    if (n === 0) return 0.0;
    const h = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let i = 0; i < n; i += 1) {
      const p = curCentered[i];
      const q = refCentered[i];
      for (let a = 0; a < 3; a += 1) {
        for (let b = 0; b < 3; b += 1) {
          h[a][b] += p[a] * q[b];
        }
      }
    }
    // S = H^T H
    const sMat = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let a = 0; a < 3; a += 1) {
      for (let b = 0; b < 3; b += 1) {
        sMat[a][b] =
          h[0][a] * h[0][b] + h[1][a] * h[1][b] + h[2][a] * h[2][b];
      }
    }
    const eig = jacobiSymmetricEigen3x3(sMat);
    const sig0 = Math.sqrt(eig.evals[0]);
    const sig1 = Math.sqrt(eig.evals[1]);
    const vCols = eig.cols;

    const hvCol = (vk) => [
      h[0][0] * vk[0] + h[0][1] * vk[1] + h[0][2] * vk[2],
      h[1][0] * vk[0] + h[1][1] * vk[1] + h[1][2] * vk[2],
      h[2][0] * vk[0] + h[2][1] * vk[1] + h[2][2] * vk[2],
    ];

    let u0;
    if (sig0 > 1e-13) {
      const hv0 = hvCol(vCols[0]);
      const n0 = Math.max(norm3(hv0), 1e-15);
      u0 = [hv0[0] / n0, hv0[1] / n0, hv0[2] / n0];
    } else {
      u0 = [1.0, 0.0, 0.0];
    }

    let u1;
    if (sig1 > 1e-13 * Math.max(1.0, sig0)) {
      const hv1 = hvCol(vCols[1]);
      const proj = dot3(hv1, u0);
      const orth = [
        hv1[0] - proj * u0[0],
        hv1[1] - proj * u0[1],
        hv1[2] - proj * u0[2],
      ];
      const n1 = norm3(orth);
      if (n1 > 1e-13) {
        u1 = [orth[0] / n1, orth[1] / n1, orth[2] / n1];
      }
    }
    if (!u1) {
      const candAxis =
        Math.abs(u0[0]) < 0.8 ? [1.0, 0.0, 0.0] : [0.0, 1.0, 0.0];
      const cr = cross3(u0, candAxis);
      const nc = Math.max(norm3(cr), 1e-15);
      u1 = [cr[0] / nc, cr[1] / nc, cr[2] / nc];
    }
    const u2 = cross3(u0, u1);
    const uCols = [u0, u1, u2];

    // Proper rotation R = U V^T
    const rot = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let a = 0; a < 3; a += 1) {
      for (let b = 0; b < 3; b += 1) {
        rot[a][b] =
          uCols[0][a] * vCols[0][b] +
          uCols[1][a] * vCols[1][b] +
          uCols[2][a] * vCols[2][b];
      }
    }

    let sumSq = 0.0;
    for (let i = 0; i < n; i += 1) {
      const p = curCentered[i];
      const q = refCentered[i];
      const rx = p[0] * rot[0][0] + p[1] * rot[1][0] + p[2] * rot[2][0];
      const ry = p[0] * rot[0][1] + p[1] * rot[1][1] + p[2] * rot[2][1];
      const rz = p[0] * rot[0][2] + p[1] * rot[1][2] + p[2] * rot[2][2];
      const dx = rx - q[0];
      const dy = ry - q[1];
      const dz = rz - q[2];
      sumSq += dx * dx + dy * dy + dz * dz;
    }
    return Math.sqrt(sumSq / n);
  }

  function computeTrajectoryMetricsJS(framesInput, optsInput) {
    const opts = Object.assign(
      { refIndex: 0, unwrap: true, align: true, bondScale: 1.20 },
      optsInput || {}
    );
    const rawFrames = Array.isArray(framesInput)
      ? framesInput
      : framesInput && Array.isArray(framesInput.frames)
      ? framesInput.frames
      : [];
    if (rawFrames.length === 0) {
      return {
        frameIndex: [],
        energyEv: [],
        deltaEnergyEv: [],
        hasEnergy: false,
        rmsdA: [],
        rawRmsdA: [],
        reactionCoord: [],
        trackedDistanceA: [],
        trackedPair: null,
        trackedPairLabel: "",
        meanCoordination: [],
      };
    }

    const baseSymbols = (
      opts.symbols ||
      (framesInput && framesInput.symbols) ||
      rawFrames[0].symbols ||
      []
    ).map(cleanElementSymbolJS);
    const baseCell = opts.cell || (framesInput && framesInput.cell) || rawFrames[0].cell || null;
    const basePbc = opts.pbc || (framesInput && framesInput.pbc) || rawFrames[0].pbc || [false, false, false];
    const nFrames = rawFrames.length;
    const nAtoms = rawFrames[0].positions ? rawFrames[0].positions.length : 0;
    const refIdx = clamp(Number(opts.refIndex || 0), 0, nFrames - 1);

    // Unwrap periodic coordinates across frames matching Trajectory._unwrapped_positions
    const unwrapped = new Array(nFrames);
    unwrapped[0] = rawFrames[0].positions.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]);
    for (let f = 1; f < nFrames; f += 1) {
      const fr = rawFrames[f];
      const curRaw = fr.positions.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]);
      const prevRaw = rawFrames[f - 1].positions;
      const cell = fr.cell !== undefined ? fr.cell : baseCell;
      const pbc = fr.pbc !== undefined ? fr.pbc : basePbc;
      const hasPbc = Boolean(cell && pbc && (pbc[0] || pbc[1] || pbc[2]));
      if (opts.unwrap && curRaw.length === nAtoms) {
        const nextU = new Array(nAtoms);
        for (let i = 0; i < nAtoms; i += 1) {
          let delta = [
            curRaw[i][0] - Number(prevRaw[i][0]),
            curRaw[i][1] - Number(prevRaw[i][1]),
            curRaw[i][2] - Number(prevRaw[i][2]),
          ];
          if (hasPbc) delta = minimumImageDispJS(delta, cell, pbc);
          nextU[i] = [
            unwrapped[f - 1][i][0] + delta[0],
            unwrapped[f - 1][i][1] + delta[1],
            unwrapped[f - 1][i][2] + delta[2],
          ];
        }
        unwrapped[f] = nextU;
      } else {
        unwrapped[f] = curRaw;
      }
    }

    const centerCoords = (pts) => {
      let cx = 0;
      let cy = 0;
      let cz = 0;
      for (const p of pts) {
        cx += p[0];
        cy += p[1];
        cz += p[2];
      }
      const invN = pts.length > 0 ? 1.0 / pts.length : 1.0;
      cx *= invN;
      cy *= invN;
      cz *= invN;
      return pts.map((p) => [p[0] - cx, p[1] - cy, p[2] - cz]);
    };

    const refPts = unwrapped[refIdx];
    const refCentered = centerCoords(refPts);

    const frameIndex = new Array(nFrames);
    const energyEv = new Array(nFrames);
    let hasEnergy = true;
    const rmsdA = new Array(nFrames);
    const rawRmsdA = new Array(nFrames);
    const cumArc = new Float64Array(nFrames);
    const meanCoordination = new Array(nFrames);

    for (let f = 0; f < nFrames; f += 1) {
      frameIndex[f] = f;
      const fr = rawFrames[f];
      const rawE =
        fr.energy != null
          ? fr.energy
          : fr.energies && fr.energies.total != null
          ? fr.energies.total
          : fr.metadata && fr.metadata.energy != null
          ? fr.metadata.energy
          : null;
      if (rawE == null || !Number.isFinite(Number(rawE))) {
        hasEnergy = false;
        energyEv[f] = 0.0;
      } else {
        energyEv[f] = Number(rawE);
      }

      const curPts = unwrapped[f];
      if (curPts.length === nAtoms && nAtoms > 0) {
        let rawSq = 0.0;
        for (let i = 0; i < nAtoms; i += 1) {
          const dx = curPts[i][0] - refPts[i][0];
          const dy = curPts[i][1] - refPts[i][1];
          const dz = curPts[i][2] - refPts[i][2];
          rawSq += dx * dx + dy * dy + dz * dz;
        }
        rawRmsdA[f] = Math.sqrt(rawSq / nAtoms);
        rmsdA[f] = opts.align
          ? kabschAlignedRmsd3D(centerCoords(curPts), refCentered)
          : rawRmsdA[f];
      } else {
        rawRmsdA[f] = 0.0;
        rmsdA[f] = 0.0;
      }

      if (f > 0 && curPts.length === nAtoms) {
        let stepSq = 0.0;
        for (let i = 0; i < nAtoms; i += 1) {
          const dx = curPts[i][0] - unwrapped[f - 1][i][0];
          const dy = curPts[i][1] - unwrapped[f - 1][i][1];
          const dz = curPts[i][2] - unwrapped[f - 1][i][2];
          stepSq += dx * dx + dy * dy + dz * dz;
        }
        cumArc[f] = cumArc[f - 1] + Math.sqrt(stepSq);
      }

      // Mean coordination number
      const symsF = (fr.symbols ? fr.symbols.map(cleanElementSymbolJS) : baseSymbols);
      const cell = fr.cell !== undefined ? fr.cell : baseCell;
      const pbc = fr.pbc !== undefined ? fr.pbc : basePbc;
      const hasPbc = Boolean(cell && pbc && (pbc[0] || pbc[1] || pbc[2]));
      const bScale = Number(opts.bondScale || 1.20);
      if (Array.isArray(fr.bonds) && fr.bonds.length > 0 && curPts.length > 0) {
        meanCoordination[f] = (2.0 * fr.bonds.length) / curPts.length;
      } else if (curPts.length > 1 && curPts.length <= 240) {
        let bondTouches = 0;
        for (let i = 0; i < curPts.length; i += 1) {
          const ri = (ELEMENT_PROPS[symsF[i] || "C"] || [6, 0.75])[1];
          for (let j = i + 1; j < curPts.length; j += 1) {
            const rj = (ELEMENT_PROPS[symsF[j] || "C"] || [6, 0.75])[1];
            const cutoff = (ri + rj) * bScale;
            let disp = [
              fr.positions[j][0] - fr.positions[i][0],
              fr.positions[j][1] - fr.positions[i][1],
              fr.positions[j][2] - fr.positions[i][2],
            ];
            if (hasPbc) disp = minimumImageDispJS(disp, cell, pbc);
            const d = norm3(disp);
            if (d > 0.25 && d <= cutoff) bondTouches += 2;
          }
        }
        meanCoordination[f] = bondTouches / curPts.length;
      } else {
        meanCoordination[f] = 0.0;
      }
    }

    const deltaEnergyEv = hasEnergy
      ? energyEv.map((e) => e - energyEv[0])
      : energyEv.map(() => 0.0);

    const totalArc = cumArc[nFrames - 1];
    const reactionCoord = Array.from({ length: nFrames }, (_, f) =>
      totalArc > 1e-12 ? cumArc[f] / totalArc : nFrames > 1 ? f / (nFrames - 1) : 0.0
    );

    // Tracked interatomic distance d_ij(t): explicit opts.atomPair or pair with max change
    let trackedPair = null;
    if (Array.isArray(opts.atomPair) && opts.atomPair.length >= 2) {
      const i0 = Number(opts.atomPair[0]);
      const j0 = Number(opts.atomPair[1]);
      if (i0 >= 0 && j0 >= 0 && i0 < nAtoms && j0 < nAtoms && i0 !== j0) {
        trackedPair = [i0, j0];
      }
    }
    const pairDistAtFrame = (fIdx, iIdx, jIdx) => {
      const fr = rawFrames[fIdx];
      const cell = fr.cell !== undefined ? fr.cell : baseCell;
      const pbc = fr.pbc !== undefined ? fr.pbc : basePbc;
      const hasPbc = Boolean(cell && pbc && (pbc[0] || pbc[1] || pbc[2]));
      let disp = [
        Number(fr.positions[jIdx][0]) - Number(fr.positions[iIdx][0]),
        Number(fr.positions[jIdx][1]) - Number(fr.positions[iIdx][1]),
        Number(fr.positions[jIdx][2]) - Number(fr.positions[iIdx][2]),
      ];
      if (hasPbc) disp = minimumImageDispJS(disp, cell, pbc);
      return norm3(disp);
    };

    if (!trackedPair && nAtoms >= 2) {
      const cap = Math.min(nAtoms, 36);
      let bestSwing = -1.0;
      for (let i = 0; i < cap; i += 1) {
        for (let j = i + 1; j < cap; j += 1) {
          const d0 = pairDistAtFrame(0, i, j);
          if (d0 > 5.5) continue;
          let loD = d0;
          let hiD = d0;
          for (let f = 1; f < nFrames; f += 1) {
            const df = pairDistAtFrame(f, i, j);
            if (df < loD) loD = df;
            if (df > hiD) hiD = df;
          }
          const swing = hiD - loD;
          if (swing > bestSwing) {
            bestSwing = swing;
            trackedPair = [i, j];
          }
        }
      }
      if (!trackedPair) trackedPair = [0, 1];
    }

    const trackedDistanceA = trackedPair
      ? Array.from({ length: nFrames }, (_, f) =>
          pairDistAtFrame(f, trackedPair[0], trackedPair[1])
        )
      : new Array(nFrames).fill(0.0);
    const sA = trackedPair ? baseSymbols[trackedPair[0]] || "A" : "";
    const sB = trackedPair ? baseSymbols[trackedPair[1]] || "B" : "";
    const trackedPairLabel = trackedPair
      ? `d(${sA}${trackedPair[0] + 1}\u2013${sB}${trackedPair[1] + 1}) (\u00c5)`
      : "";

    return {
      frameIndex,
      frame_index: frameIndex,
      energyEv,
      energy_ev: energyEv,
      deltaEnergyEv,
      delta_energy_ev: deltaEnergyEv,
      hasEnergy,
      has_energy: hasEnergy,
      rmsdA,
      rmsd_a: rmsdA,
      rawRmsdA,
      raw_rmsd_a: rawRmsdA,
      reactionCoord,
      reaction_coord: reactionCoord,
      trackedDistanceA,
      tracked_distance_a: trackedDistanceA,
      trackedPair,
      tracked_pair: trackedPair,
      trackedPairLabel,
      tracked_pair_label: trackedPairLabel,
      meanCoordination,
      mean_coordination: meanCoordination,
    };
  }

  // ---------------------------------------------------------------------------
  // 3. Client-Side 2D Scientific File Parsers & 10 Curated Domain Datasets
  // ---------------------------------------------------------------------------

  function splitTouchingFloatsJS(text) {
    return String(text || "").replace(/(\d)([+-]\d)/g, "$1 $2");
  }

  function tryParseFloatRowJS(line) {
    const cleaned = splitTouchingFloatsJS(line).trim();
    if (!cleaned) return null;
    const toks = cleaned.split(/\s+/);
    const out = new Array(toks.length);
    for (let i = 0; i < toks.length; i += 1) {
      const v = Number(toks[i]);
      if (!Number.isFinite(v)) return null;
      out[i] = v;
    }
    return out;
  }

  function parseQEBandsTextJS(text, filename, opts) {
    const lines = text.split(/\r?\n/);
    const header = lines[0] || "";
    const mNb = header.match(/nbnd\s*=\s*(\d+)/i);
    const mNk = header.match(/nks\s*=\s*(\d+)/i);
    if (!mNb || !mNk) {
      throw new Error(`Invalid QE bands header in "${filename}".`);
    }
    const nbnd = parseInt(mNb[1], 10);
    const nks = parseInt(mNk[1], 10);
    const nNeeded = nks * (3 + nbnd);
    const body = splitTouchingFloatsJS(lines.slice(1).join(" ").replace(/\//g, " "))
      .trim()
      .split(/\s+/);
    if (body.length < nNeeded) {
      throw new Error(
        `Truncated QE bands data in "${filename}": expected ${nNeeded} values.`
      );
    }
    const kCoords = new Array(nks);
    const eigSpin0 = new Array(nks);
    const kDist = new Array(nks);
    kDist[0] = 0.0;
    let ptr = 0;
    for (let ik = 0; ik < nks; ik += 1) {
      const kx = Number(body[ptr]);
      const ky = Number(body[ptr + 1]);
      const kz = Number(body[ptr + 2]);
      ptr += 3;
      kCoords[ik] = [kx, ky, kz];
      if (ik > 0) {
        const prev = kCoords[ik - 1];
        kDist[ik] = kDist[ik - 1] + Math.hypot(kx - prev[0], ky - prev[1], kz - prev[2]);
      }
      const row = new Array(nbnd);
      for (let ib = 0; ib < nbnd; ib += 1) {
        row[ib] = Number(body[ptr + ib]);
      }
      ptr += nbnd;
      eigSpin0[ik] = row;
    }
    // Auto-estimate VBM when fermiEnergy not given (max band below conduction gap or 4th valence band)
    let fermi = opts && opts.fermiEnergy != null ? Number(opts.fermiEnergy) : 0.0;
    if (opts && opts.autoAlignVbm && nbnd >= 5) {
      let vbm = -Infinity;
      for (let ik = 0; ik < nks; ik += 1) {
        const sortedK = eigSpin0[ik].slice().sort((a, b) => a - b);
        if (sortedK[3] > vbm) vbm = sortedK[3];
      }
      if (Number.isFinite(vbm)) fermi = vbm;
    }
    return {
      kind: "bands",
      plot_type: "plot_bands",
      name: filename || "QE Electronic Bands",
      units: { x: "1/\u00c5", y: "eV" },
      provenance: `Parsed from Quantum ESPRESSO bands.x (${filename || "bands.dat"})`,
      data: {
        k_distances: kDist,
        k_coords: kCoords,
        eigenvalues: [eigSpin0],
        fermi_energy: fermi,
        k_ticks: [],
        k_labels: [],
      },
    };
  }

  function parseQEDosTextJS(text, filename) {
    const lines = text.split(/\r?\n/);
    let fermi = 0.0;
    const energies = [];
    const totalDos = [];
    const spinDown = [];
    let hasSpinDown = false;
    for (const raw of lines) {
      const s = raw.trim();
      if (!s) continue;
      if (s.startsWith("#")) {
        const mEf = s.match(/EFermi\s*=\s*([-+]?\d*\.?\d+)/i);
        if (mEf) fermi = Number(mEf[1]);
        continue;
      }
      const row = tryParseFloatRowJS(s);
      if (!row || row.length < 2) continue;
      energies.push(row[0]);
      totalDos.push(row[1]);
      if (row.length >= 4) {
        hasSpinDown = true;
        spinDown.push(row[2]);
      }
    }
    if (!energies.length) {
      throw new Error(`No DOS rows found in QE dos.dat "${filename}".`);
    }
    return {
      kind: "dos",
      plot_type: "plot_dos",
      name: filename || "QE Total DOS",
      units: { x: "eV", y: "states/eV" },
      provenance: `Parsed from Quantum ESPRESSO dos.x (${filename || "dos.dat"})`,
      data: {
        energies,
        total_dos: totalDos,
        spin_down_dos: hasSpinDown ? spinDown : null,
        fermi_energy: fermi,
      },
    };
  }

  function parseVaspDoscarTextJS(text, filename) {
    const lines = text.split(/\r?\n/);
    if (lines.length < 7) {
      throw new Error(`Truncated VASP DOSCAR file "${filename}".`);
    }
    const hdr = splitTouchingFloatsJS(lines[5]).trim().split(/\s+/);
    if (hdr.length < 4) {
      throw new Error(`Invalid VASP DOSCAR line-6 header in "${filename}".`);
    }
    const nedos = parseInt(hdr[2], 10);
    const fermi = Number(hdr[3]);
    if (!Number.isFinite(nedos) || nedos <= 0 || !Number.isFinite(fermi)) {
      throw new Error(`Malformed VASP DOSCAR NEDOS/EFermi in "${filename}".`);
    }
    const energies = [];
    const totalDos = [];
    const spinDown = [];
    let hasSpin = false;
    const endLine = Math.min(lines.length, 6 + nedos);
    for (let i = 6; i < endLine; i += 1) {
      const row = tryParseFloatRowJS(lines[i]);
      if (!row || row.length < 2) continue;
      energies.push(row[0]);
      totalDos.push(row[1]);
      if (row.length >= 5) {
        hasSpin = true;
        spinDown.push(row[2]);
      }
    }
    if (!energies.length) {
      throw new Error(`No DOS rows found in VASP DOSCAR "${filename}".`);
    }
    return {
      kind: "dos",
      plot_type: "plot_dos",
      name: filename || "VASP DOSCAR",
      units: { x: "eV", y: "states/eV" },
      provenance: `Parsed from VASP DOSCAR (${filename || "DOSCAR"})`,
      data: {
        energies,
        total_dos: totalDos,
        spin_down_dos: hasSpin ? spinDown : null,
        fermi_energy: fermi,
      },
    };
  }

  function parseVaspEigenvalTextJS(text, filename, opts) {
    const lines = text.split(/\r?\n/);
    if (lines.length < 8) {
      throw new Error(`Truncated VASP EIGENVAL file "${filename}".`);
    }
    const topToks = lines[0].trim().split(/\s+/);
    const nSpin = parseInt(topToks[3] || "1", 10);
    const hdr = lines[5].trim().split(/\s+/);
    const nK = parseInt(hdr[1], 10);
    const nBands = parseInt(hdr[2], 10);
    if (
      !Number.isFinite(nSpin) ||
      nSpin <= 0 ||
      !Number.isFinite(nK) ||
      nK <= 0 ||
      !Number.isFinite(nBands) ||
      nBands <= 0
    ) {
      throw new Error(`Invalid VASP EIGENVAL dimensions in "${filename}".`);
    }

    let cursor = 6;
    const kCoords = new Array(nK);
    const eig = Array.from({ length: nSpin }, () =>
      Array.from({ length: nK }, () => new Array(nBands))
    );
    const occ = Array.from({ length: nSpin }, () =>
      Array.from({ length: nK }, () => new Array(nBands))
    );
    let hasOcc = true;

    for (let ik = 0; ik < nK; ik += 1) {
      while (cursor < lines.length && !lines[cursor].trim()) cursor += 1;
      if (cursor >= lines.length) {
        throw new Error(`Truncated EIGENVAL k-points in "${filename}".`);
      }
      const kRow = tryParseFloatRowJS(lines[cursor]);
      if (!kRow || kRow.length < 3) {
        throw new Error(`Invalid EIGENVAL k-point line ${cursor + 1}.`);
      }
      kCoords[ik] = [kRow[0], kRow[1], kRow[2]];
      cursor += 1;
      for (let ib = 0; ib < nBands; ib += 1) {
        while (cursor < lines.length && !lines[cursor].trim()) cursor += 1;
        if (cursor >= lines.length) {
          throw new Error(`Truncated EIGENVAL bands in "${filename}".`);
        }
        const vals = tryParseFloatRowJS(lines[cursor]);
        if (!vals || vals.length < 2) {
          throw new Error(`Invalid EIGENVAL band line ${cursor + 1}.`);
        }
        eig[0][ik][ib] = vals[1];
        if (nSpin === 2 && vals.length >= 3) {
          eig[1][ik][ib] = vals[2];
        }
        if (nSpin === 1 && vals.length >= 3) {
          occ[0][ik][ib] = vals[2];
        } else if (nSpin === 2 && vals.length >= 5) {
          occ[0][ik][ib] = vals[3];
          occ[1][ik][ib] = vals[4];
        } else {
          hasOcc = false;
        }
        cursor += 1;
      }
    }

    let bMat = null;
    if (opts && Array.isArray(opts.cell) && opts.cell.length === 3) {
      const invC = inv3x3(opts.cell);
      const tp = 2.0 * Math.PI;
      bMat = [
        [tp * invC[0][0], tp * invC[1][0], tp * invC[2][0]],
        [tp * invC[0][1], tp * invC[1][1], tp * invC[2][1]],
        [tp * invC[0][2], tp * invC[1][2], tp * invC[2][2]],
      ];
    }

    const kDist = new Array(nK);
    kDist[0] = 0.0;
    for (let ik = 1; ik < nK; ik += 1) {
      let diff = [
        kCoords[ik][0] - kCoords[ik - 1][0],
        kCoords[ik][1] - kCoords[ik - 1][1],
        kCoords[ik][2] - kCoords[ik - 1][2],
      ];
      if (bMat) diff = vecMat3(diff, bMat);
      kDist[ik] = kDist[ik - 1] + norm3(diff);
    }

    let fermi = opts && opts.fermiEnergy != null ? Number(opts.fermiEnergy) : 0.0;
    if (opts && opts.fermiEnergy == null && hasOcc) {
      let vbm = -Infinity;
      for (let s = 0; s < nSpin; s += 1) {
        for (let ik = 0; ik < nK; ik += 1) {
          for (let ib = 0; ib < nBands; ib += 1) {
            if (occ[s][ik][ib] > 0.5 && eig[s][ik][ib] > vbm) {
              vbm = eig[s][ik][ib];
            }
          }
        }
      }
      if (Number.isFinite(vbm)) fermi = vbm;
    }

    return {
      kind: "bands",
      plot_type: "plot_bands",
      name: filename || "VASP EIGENVAL",
      units: { x: bMat ? "1/\u00c5" : "fractional k", y: "eV" },
      provenance: `Parsed from VASP EIGENVAL (${filename || "EIGENVAL"})`,
      data: {
        k_distances: kDist,
        k_coords: kCoords,
        eigenvalues: eig,
        occupations: hasOcc ? occ : null,
        fermi_energy: fermi,
        k_ticks: [],
        k_labels: [],
      },
    };
  }

  function parseLobsterCohpcarTextJS(text, filename) {
    const lines = text.split(/\r?\n/);
    if (lines.length < 4) {
      throw new Error(`Truncated LOBSTER COHPCAR file "${filename}".`);
    }
    const isCoop =
      lines[0].toLowerCase().includes("coop") ||
      lines[0].toLowerCase().includes("overlap");
    const metaToks = lines[1].trim().split(/\s+/);
    if (metaToks.length < 2) {
      throw new Error(`Malformed LOBSTER count header in "${filename}".`);
    }
    const nPairs = parseInt(metaToks[0], 10);
    const nSpins = parseInt(metaToks[1], 10);
    if (!Number.isFinite(nPairs) || nPairs < 1 || (nSpins !== 1 && nSpins !== 2)) {
      throw new Error(`Unsupported LOBSTER pair/spin counts in "${filename}".`);
    }
    const labels = [];
    let cursor = 2;
    while (cursor < lines.length && labels.length < nPairs) {
      const stripped = lines[cursor].trim();
      if (!stripped) {
        cursor += 1;
        continue;
      }
      if (tryParseFloatRowJS(stripped) !== null && labels.length > 0) {
        break;
      }
      labels.push(stripped);
      cursor += 1;
    }
    while (labels.length < nPairs) {
      labels.push(labels.length === 0 ? "Average" : `Interaction_${labels.length}`);
    }

    const expectedCols = 1 + 2 * nPairs * nSpins;
    const rows = [];
    for (let i = cursor; i < lines.length; i += 1) {
      const vals = tryParseFloatRowJS(lines[i]);
      if (!vals) continue;
      if (vals.length < expectedCols) {
        throw new Error(
          `LOBSTER row has ${vals.length} columns, expected ${expectedCols}.`
        );
      }
      rows.push(vals);
    }
    if (!rows.length) {
      throw new Error(`No numeric COHP rows found in "${filename}".`);
    }

    const energies = rows.map((r) => r[0]);
    const cohp = {};
    const icohp = {};
    const spinDownCohp = {};
    const spinDownIcohp = {};
    const dnOffset = 1 + 2 * nPairs;
    for (let idx = 0; idx < labels.length; idx += 1) {
      const lbl = labels[idx];
      cohp[lbl] = rows.map((r) => r[1 + 2 * idx]);
      icohp[lbl] = rows.map((r) => r[2 + 2 * idx]);
      if (nSpins === 2) {
        spinDownCohp[lbl] = rows.map((r) => r[dnOffset + 2 * idx]);
        spinDownIcohp[lbl] = rows.map((r) => r[dnOffset + 1 + 2 * idx]);
      }
    }

    return {
      kind: "cohp",
      plot_type: "plot_cohp",
      name: filename || "LOBSTER pCOHP",
      units: { x: isCoop ? "COOP" : "-pCOHP", y: "eV" },
      provenance: `Parsed from LOBSTER (${filename || "COHPCAR.lobster"})`,
      data: {
        energies,
        cohp,
        icohp,
        spin_down_cohp: nSpins === 2 ? spinDownCohp : {},
        spin_down_icohp: nSpins === 2 ? spinDownIcohp : {},
        interactions: labels,
        fermi_energy: 0.0,
        is_coop: isCoop,
        minus_cohp: !isCoop,
      },
    };
  }

  function cleanPhonopyQLabel(raw) {
    const t = String(raw || "")
      .trim()
      .replace(/^['"]|['"]$/g, "")
      .replace(/\\\\/g, "\\");
    if (t === "\\Gamma" || t === "$\\Gamma$" || t.toLowerCase() === "gamma") {
      return "\u0393";
    }
    return t.replace(/\$/g, "");
  }

  function parsePhonopyBandYamlJS(text, filename) {
    const lines = text.split(/\r?\n/);
    const segCounts = [];
    const segPairs = [];
    let section = "";

    for (const line of lines) {
      const stripped = line.trim();
      if (!stripped || stripped.startsWith("#")) continue;
      if (stripped === "phonon:") break;
      if (stripped.startsWith("segment_nqpoint:")) {
        section = "seg";
        continue;
      }
      if (stripped.startsWith("labels:")) {
        section = "lbl";
        continue;
      }
      if (!stripped.startsWith("-")) {
        section = "";
        continue;
      }
      if (section === "seg") {
        const v = stripped.replace(/^-/, "").trim();
        if (/^\d+$/.test(v)) segCounts.push(parseInt(v, 10));
      } else if (section === "lbl") {
        const matches = Array.from(stripped.matchAll(/['"]([^'"]+)['"]/g));
        if (matches.length >= 2) {
          segPairs.push([
            cleanPhonopyQLabel(matches[0][1]),
            cleanPhonopyQLabel(matches[1][1]),
          ]);
        }
      }
    }

    const qDists = [];
    const branches = [];
    const inlineLabels = {};
    let curFreqs = null;

    for (const line of lines) {
      const stripped = line.trim();
      if (stripped.startsWith("- q-position:")) {
        if (curFreqs !== null) branches.push(curFreqs);
        curFreqs = [];
        continue;
      }
      if (stripped.startsWith("- distance:")) {
        if (curFreqs !== null) branches.push(curFreqs);
        curFreqs = [];
        const val = Number(stripped.replace(/^-\s*distance:/, "").trim());
        if (!Number.isFinite(val)) {
          throw new Error(`Malformed Phonopy distance in "${filename}".`);
        }
        qDists.push(val);
        continue;
      }
      if (curFreqs === null) continue;
      if (stripped.startsWith("distance:")) {
        const val = Number(stripped.split(":", 2)[1].trim());
        if (!Number.isFinite(val)) {
          throw new Error(`Malformed Phonopy distance in "${filename}".`);
        }
        qDists.push(val);
      } else if (stripped.startsWith("label:")) {
        inlineLabels[qDists.length - 1] = cleanPhonopyQLabel(
          stripped.split(":", 2)[1]
        );
      } else if (stripped.startsWith("frequency:")) {
        const val = Number(stripped.split(":", 2)[1].trim());
        if (!Number.isFinite(val)) {
          throw new Error(`Malformed Phonopy frequency in "${filename}".`);
        }
        curFreqs.push(val);
      }
    }
    if (curFreqs !== null) branches.push(curFreqs);
    if (!qDists.length || qDists.length !== branches.length) {
      throw new Error(`Could not extract phonon q-path from "${filename}".`);
    }

    const qTicks = [];
    const qLabels = [];
    const sumSeg = segCounts.reduce((a, b) => a + b, 0);
    if (segCounts.length > 0 && sumSeg === qDists.length) {
      let cur = 0;
      for (let sIdx = 0; sIdx < segCounts.length; sIdx += 1) {
        const cnt = segCounts[sIdx];
        if (cnt <= 0) continue;
        const iStart = cur;
        const iEnd = cur + cnt - 1;
        const startLbl =
          sIdx < segPairs.length ? segPairs[sIdx][0] : inlineLabels[iStart] || "";
        const endLbl =
          sIdx < segPairs.length ? segPairs[sIdx][1] : inlineLabels[iEnd] || "";
        if (qTicks.length > 0 && Math.abs(qDists[iStart] - qTicks[qTicks.length - 1]) < 1e-7) {
          const prevLbl = qLabels[qLabels.length - 1];
          if (startLbl && prevLbl && startLbl !== prevLbl) {
            qLabels[qLabels.length - 1] = `${prevLbl}|${startLbl}`;
          }
        } else {
          qTicks.push(qDists[iStart]);
          qLabels.push(startLbl);
        }
        qTicks.push(qDists[iEnd]);
        qLabels.push(endLbl);
        cur += cnt;
      }
    } else {
      for (const kStr of Object.keys(inlineLabels).sort((a, b) => Number(a) - Number(b))) {
        const idx = Number(kStr);
        qTicks.push(qDists[idx]);
        qLabels.push(inlineLabels[idx]);
      }
    }

    return {
      kind: "phonons",
      plot_type: "plot_phonon_bands",
      name: filename || "Phonopy Phonon Dispersion",
      units: { x: "q-path", y: "THz" },
      provenance: `Parsed from Phonopy band.yaml (${filename || "band.yaml"})`,
      data: {
        q_distances: qDists,
        frequencies: branches,
        q_ticks: qTicks,
        q_labels: qLabels,
        unit: "THz",
      },
    };
  }

  function parseGromacsXvgTextJS(text, filename) {
    const lines = text.split(/\r?\n/);
    let title = "";
    let xLabel = "x";
    let yLabel = "y";
    const rows = [];
    for (const line of lines) {
      const s = line.trim();
      if (!s || s.startsWith("#") || s.startsWith("&")) continue;
      if (s.startsWith("@")) {
        const mTitle = s.match(/@\s*title\s+"([^"]*)"/i);
        if (mTitle) title = mTitle[1];
        const mXl = s.match(/@\s*xaxis\s+label\s+"([^"]*)"/i);
        if (mXl) xLabel = mXl[1];
        const mYl = s.match(/@\s*yaxis\s+label\s+"([^"]*)"/i);
        if (mYl) yLabel = mYl[1];
        continue;
      }
      const vals = tryParseFloatRowJS(s);
      if (vals && vals.length >= 2) rows.push(vals);
    }
    if (!rows.length) {
      throw new Error(`No numeric series rows found in GROMACS XVG "${filename}".`);
    }
    const isRdf =
      yLabel.toLowerCase().includes("g(r)") ||
      title.toLowerCase().includes("radial");
    const x = rows.map((r) => r[0]);
    const y = rows.map((r) => r[1]);
    return {
      kind: isRdf ? "rdf" : "spectrum",
      plot_type: isRdf ? "plot_rdf" : "plot_spectrum",
      name: title || filename || "GROMACS XVG Series",
      units: { x: xLabel, y: yLabel },
      provenance: `Parsed from GROMACS XVG (${filename || "data.xvg"})`,
      data: {
        x,
        y,
        r: isRdf ? x : undefined,
        g_r: isRdf ? y : undefined,
        x_label: xLabel,
        y_label: yLabel,
        modality: isRdf ? "rdf" : "xvg",
      },
    };
  }

  function splitCsvLineJS(line, delimiter) {
    if (delimiter === "ws") {
      return line.trim().split(/\s+/);
    }
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && i + 1 < line.length && line[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === delimiter && !inQuotes) {
        out.push(cur.trim());
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur.trim());
    return out;
  }

  function parseDelimitedTableTextJS(text, filename, opts) {
    const lines = text
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0 && !l.startsWith("#") && !l.startsWith(";"));
    if (lines.length === 0) {
      throw new Error(`No data rows found in "${filename}".`);
    }
    const lowName = String(filename || "").toLowerCase();
    let delim = "ws";
    if (lowName.endsWith(".tsv") || lines[0].includes("\t")) {
      delim = "\t";
    } else if (lowName.endsWith(".csv") || lines[0].includes(",")) {
      delim = ",";
    }

    const firstToks = splitCsvLineJS(lines[0], delim);
    const firstAllNums =
      firstToks.length >= 2 && firstToks.every((t) => t !== "" && Number.isFinite(Number(t)));
    let headers = [];
    let startRow = 0;
    if (!firstAllNums) {
      headers = firstToks.map((h) => h.replace(/^['"]|['"]$/g, "").trim());
      startRow = 1;
    }

    const rows = [];
    const labelsCol = [];
    let labelColIdx = -1;
    for (let i = startRow; i < lines.length; i += 1) {
      const toks = splitCsvLineJS(lines[i], delim);
      if (toks.length < 2) continue;
      if (labelColIdx < 0 && i === startRow) {
        for (let c = 2; c < toks.length; c += 1) {
          if (toks[c] !== "" && !Number.isFinite(Number(toks[c]))) {
            labelColIdx = c;
            break;
          }
        }
      }
      const xVal = Number(toks[0]);
      const yVal = Number(toks[1]);
      if (!Number.isFinite(xVal) || !Number.isFinite(yVal)) continue;
      const numRow = [xVal, yVal];
      for (let c = 2; c < toks.length; c += 1) {
        if (c === labelColIdx) continue;
        const v = Number(toks[c]);
        if (Number.isFinite(v)) numRow.push(v);
      }
      rows.push(numRow);
      if (labelColIdx >= 0 && toks[labelColIdx]) {
        labelsCol.push(toks[labelColIdx].replace(/^['"]|['"]$/g, ""));
      }
    }
    if (!rows.length) {
      throw new Error(`Could not parse numeric (x, y) columns from "${filename}".`);
    }

    const x = rows.map((r) => r[0]);
    const y = rows.map((r) => r[1]);
    const h0 = (headers[0] || "x").toLowerCase();
    const h1 = (headers[1] || "y").toLowerCase();
    const h2 = (headers[2] || "").toLowerCase();
    const hasErr =
      rows[0].length >= 3 &&
      (h2.includes("err") || h2.includes("sigma") || h2.includes("std") || h2.includes("unc"));
    const yErr = hasErr ? rows.map((r) => Math.abs(r[2])) : null;

    const explicitKind = opts && opts.kind ? String(opts.kind).toLowerCase() : "";
    let kind = explicitKind || "spectrum";
    let plotType = "plot_spectrum";
    let invertX = false;

    if (!explicitKind) {
      if (h0.includes("2theta") || h0.includes("two_theta")) {
        kind = "xrd";
        plotType = "plot_xrd";
      } else if (h0.includes("wavenumber") || h0.includes("cm-1") || h0.includes("cm^-1")) {
        kind = "spectrum";
        plotType = "plot_spectrum";
        invertX = true;
      } else if (h0.includes("ppm") || h0.includes("shift")) {
        kind = "nmr";
        plotType = "plot_nmr";
        invertX = true;
      } else if (h0.includes("binding") || h0 === "be" || h0.startsWith("be ")) {
        kind = "xps";
        plotType = "plot_xps";
        invertX = true;
      } else if (h0.includes("vol") && (h1.includes("energ") || h1.startsWith("e"))) {
        kind = "eos";
        plotType = "plot_eos";
      } else if (h0.includes("pot") && h1.includes("cur")) {
        kind = "cv";
        plotType = "plot_cyclic_voltammetry";
      } else if (h0.includes("cap") && h1.includes("volt")) {
        kind = "battery";
        plotType = "plot_battery_profile";
      } else if (
        (h0.includes("true") || h0.includes("ref") || h0.includes("dft")) &&
        (h1.includes("pred") || h1.includes("ml"))
      ) {
        kind = "parity";
        plotType = "plot_parity";
      } else if (h0.includes("comp") || h0.includes("x_b") || h0.includes("mole")) {
        kind = "hull_2d";
        plotType = "plot_phase_diagram_2d";
      }
    }

    const dataObj = {
      x,
      y,
      x_label: headers[0] || "x",
      y_label: headers[1] || "y",
      invert_x: invertX,
    };
    if (yErr) dataObj.y_err = yErr;
    if (labelsCol.length === x.length) dataObj.labels = labelsCol;
    if (!hasErr && rows[0].length >= 3) {
      dataObj.extra_series = [];
      for (let c = 2; c < rows[0].length; c += 1) {
        dataObj.extra_series.push({
          label: headers[c] || `Series ${c}`,
          y: rows.map((r) => r[c]),
        });
      }
    }
    if (kind === "eos") {
      dataObj.volumes = x;
      dataObj.energies = y;
      if (x.length >= 4) dataObj.fit = fitBirchMurnaghanJS(x, y);
    } else if (kind === "xps") {
      const sh = computeShirleyBackgroundJS(x, y);
      dataObj.binding_energy = sh.binding_energy;
      dataObj.counts = sh.counts;
      dataObj.background = sh.background;
    } else if (kind === "cv") {
      dataObj.potential = x;
      dataObj.current = y;
    } else if (kind === "battery") {
      dataObj.capacity = x;
      dataObj.voltage = y;
    } else if (kind === "parity") {
      dataObj.y_true = x;
      dataObj.y_pred = y;
      if (yErr) dataObj.y_std = yErr;
    } else if (kind === "hull_2d") {
      dataObj.compositions = x;
      dataObj.energies = y;
    }

    return {
      kind,
      plot_type: plotType,
      name: filename || "Tabular 2D Dataset",
      units: { x: headers[0] || "", y: headers[1] || "" },
      provenance: `Parsed from delimited table (${filename || "table.csv"})`,
      data: dataObj,
    };
  }

  function parse2DFileJS(content, filenameInput, optsInput) {
    let rawContent = content;
    let rawFilename = filenameInput;
    if (
      typeof rawContent === "string" &&
      typeof rawFilename === "string" &&
      !rawContent.includes("\n") &&
      rawContent.length < 160 &&
      /^[a-z0-9_.\-/\\]+$/i.test(rawContent.trim()) &&
      (rawFilename.includes("\n") ||
        rawFilename.trim().startsWith("{") ||
        rawFilename.trim().startsWith("["))
    ) {
      rawContent = filenameInput;
      rawFilename = content;
    }
    const opts = Object.assign({ maxBytes: 32 * 1024 * 1024 }, optsInput || {});
    const filename = String(rawFilename || "dataset.dat").trim();
    const baseName = filename.split(/[\\/]/).pop() || filename;
    const lowName = baseName.toLowerCase();
    const text = String(rawContent == null ? "" : rawContent);
    if (text.length > Number(opts.maxBytes)) {
      throw new Error(
        `2D file "${baseName}" exceeds client size limit (${opts.maxBytes} bytes).`
      );
    }
    const trimmed = text.trim();
    if (!trimmed) {
      throw new Error(`2D file "${baseName}" is empty.`);
    }

    const fmt = String(opts.format || "").trim().toLowerCase();

    if (
      fmt === "json" ||
      lowName.endsWith(".json") ||
      trimmed.startsWith("{") ||
      trimmed.startsWith("[")
    ) {
      let parsed;
      try {
        parsed = JSON.parse(trimmed);
      } catch (err) {
        throw new Error(`Invalid JSON in "${baseName}": ${err.message}`);
      }
      if (
        parsed &&
        typeof parsed === "object" &&
        !Array.isArray(parsed) &&
        parsed.schema_version &&
        parsed.datasets
      ) {
        const proj = parseProjectObjectJS(parsed);
        const dsIds = Object.keys(proj.datasets);
        if (!dsIds.length) {
          throw new Error(`Project "${baseName}" contains zero 2D datasets.`);
        }
        const pickId =
          opts.datasetId && proj.datasets[opts.datasetId]
            ? opts.datasetId
            : dsIds[0];
        return Object.assign({ dataset_id: pickId, project: proj }, proj.datasets[pickId]);
      }
      if (Array.isArray(parsed)) {
        const xs = parsed.map((row, idx) =>
          Array.isArray(row) ? Number(row[0]) : Number(row.x != null ? row.x : idx)
        );
        const ys = parsed.map((row) =>
          Array.isArray(row) ? Number(row[1]) : Number(row.y)
        );
        return {
          kind: "spectrum",
          plot_type: "plot_spectrum",
          name: baseName,
          units: { x: "x", y: "y" },
          provenance: `Parsed from JSON array (${baseName})`,
          data: { x: xs, y: ys, x_label: "x", y_label: "y" },
        };
      }
      if (parsed && typeof parsed === "object" && parsed.kind && parsed.data) {
        return {
          kind: String(parsed.kind),
          plot_type: String(parsed.plot_type || defaultPlotTypeForKind(parsed.kind)),
          name: String(parsed.name || baseName),
          units: Object.assign({}, parsed.units || {}),
          provenance: String(parsed.provenance || `Parsed from JSON (${baseName})`),
          data: parsed.data,
        };
      }
      if (parsed && typeof parsed === "object" && Array.isArray(parsed.x) && Array.isArray(parsed.y)) {
        return {
          kind: String(parsed.kind || "spectrum"),
          plot_type: String(parsed.plot_type || "plot_spectrum"),
          name: String(parsed.name || baseName),
          units: Object.assign({ x: parsed.x_label || "x", y: parsed.y_label || "y" }, parsed.units || {}),
          provenance: `Parsed from JSON (${baseName})`,
          data: parsed,
        };
      }
      throw new Error(`Unrecognized 2D JSON structure in "${baseName}".`);
    }

    if (
      fmt === "phonopy" ||
      lowName.endsWith(".yaml") ||
      lowName.endsWith(".yml") ||
      (trimmed.includes("phonon:") && trimmed.includes("- q-position:"))
    ) {
      return parsePhonopyBandYamlJS(text, baseName);
    }

    if (
      fmt === "cohpcar" ||
      fmt === "lobster" ||
      lowName.includes("cohp") ||
      lowName.includes("coop") ||
      lowName.endsWith(".lobster") ||
      /^lobster\b/i.test(trimmed)
    ) {
      return parseLobsterCohpcarTextJS(text, baseName);
    }

    if (
      fmt === "qe_bands" ||
      (trimmed.startsWith("&plot") && /nbnd\s*=/i.test(trimmed) && /nks\s*=/i.test(trimmed))
    ) {
      return parseQEBandsTextJS(text, baseName, opts);
    }

    if (fmt === "doscar" || lowName === "doscar" || lowName.endsWith(".doscar")) {
      return parseVaspDoscarTextJS(text, baseName);
    }

    if (fmt === "eigenval" || lowName === "eigenval" || lowName.endsWith(".eigenval")) {
      return parseVaspEigenvalTextJS(text, baseName, opts);
    }

    if (
      fmt === "xvg" ||
      lowName.endsWith(".xvg") ||
      /^@\s*(title|xaxis|yaxis|TYPE)/m.test(trimmed)
    ) {
      return parseGromacsXvgTextJS(text, baseName);
    }

    if (
      fmt === "qe_dos" ||
      lowName === "dos.dat" ||
      /^#.*EFermi\s*=/im.test(trimmed)
    ) {
      return parseQEDosTextJS(text, baseName);
    }

    // Heuristic detection for unnamed VASP DOSCAR / EIGENVAL content blobs
    const headLines = text.split(/\r?\n/, 10);
    if (headLines.length >= 8) {
      const l0 = headLines[0].trim().split(/\s+/);
      const l5 = headLines[5].trim().split(/\s+/);
      if (
        l0.length === 4 &&
        l0.every((t) => /^\d+$/.test(t)) &&
        l5.length === 3 &&
        l5.every((t) => /^\d+$/.test(t))
      ) {
        return parseVaspEigenvalTextJS(text, baseName, opts);
      }
      if (
        l0.length >= 4 &&
        l0.slice(0, 4).every((t) => /^\d+$/.test(t)) &&
        l5.length >= 4 &&
        /^\d+$/.test(l5[2]) &&
        Number.isFinite(Number(l5[0])) &&
        Number.isFinite(Number(l5[1])) &&
        Number.isFinite(Number(l5[3]))
      ) {
        return parseVaspDoscarTextJS(text, baseName);
      }
    }

    return parseDelimitedTableTextJS(text, baseName, opts);
  }

  // Canonical 10 Plot Families & Curated Real Scientific Datasets
  const PLOT_FAMILIES_2D = Object.freeze([
    Object.freeze({
      id: "xrd_live",
      number: 1,
      label: "Live Powder XRD",
      kind: "xrd",
      plot_type: "plot_xrd",
      summary: "Kinematical Bragg reflections & Cromer-Mann form factors from active 3D crystal.",
    }),
    Object.freeze({
      id: "spectrum_ir",
      number: 2,
      label: "IR / UV-Vis Spectrum",
      kind: "spectrum",
      plot_type: "plot_spectrum",
      summary: "Broadened vibrational FT-IR & electronic UV-Vis stick + envelope spectra.",
    }),
    Object.freeze({
      id: "nmr_1h",
      number: 3,
      label: "\u00b9H NMR Multiplet",
      kind: "nmr",
      plot_type: "plot_nmr",
      summary: "First-order J-coupling splitting trees, Lorentzian lines, and proton integrals.",
    }),
    Object.freeze({
      id: "xps_core",
      number: 4,
      label: "XPS Core-Level",
      kind: "xps",
      plot_type: "plot_xps",
      summary: "Iterative inelastic Shirley background, Voigt chemical states, and fit residuals.",
    }),
    Object.freeze({
      id: "bands_dos",
      number: 5,
      label: "Electronic Bands & DOS",
      kind: "bands_dos",
      plot_type: "plot_bands_dos",
      summary: "Synchronized k-path band dispersion and Fermi-aligned density of states.",
    }),
    Object.freeze({
      id: "cohp_phonons",
      number: 6,
      label: "COHP & Phonon Dispersion",
      kind: "phonons",
      plot_type: "plot_phonon_bands",
      summary: "Harmonic Phonopy q-path dispersions and LOBSTER -pCOHP bonding analysis.",
    }),
    Object.freeze({
      id: "electrochem",
      number: 7,
      label: "Electrochemistry",
      kind: "cv",
      plot_type: "plot_cyclic_voltammetry",
      summary: "Reversible CV scans, Tafel overpotential slopes, and battery V(Q) / dQ/dV.",
    }),
    Object.freeze({
      id: "thermo_catalysis",
      number: 8,
      label: "Thermodynamics & Catalysis",
      kind: "eos",
      plot_type: "plot_eos",
      summary: "3rd-order Birch-Murnaghan EOS, convex hulls, Sabatier volcanos, and defect E^f(E_F).",
    }),
    Object.freeze({
      id: "reaction_neb",
      number: 9,
      label: "Reaction Profile / NEB",
      kind: "reaction_profile",
      plot_type: "plot_neb",
      summary: "Minimum-energy reaction pathways with transition-state TS and activation barrier Ea.",
    }),
    Object.freeze({
      id: "mlip_parity",
      number: 10,
      label: "MLIP Parity & Uncertainty",
      kind: "parity",
      plot_type: "plot_parity",
      summary: "Reference vs. predicted y = x parity scatter with \u00b1\u03c3 uncertainty bars & MAE/RMSE/R\u00b2.",
    }),
  ]);

  function buildDefaultNaClCrystalJS() {
    const a = 5.6402;
    const cell = [
      [a, 0.0, 0.0],
      [0.0, a, 0.0],
      [0.0, 0.0, a],
    ];
    const frac = [
      [0.0, 0.0, 0.0],
      [0.0, 0.5, 0.5],
      [0.5, 0.0, 0.5],
      [0.5, 0.5, 0.0],
      [0.5, 0.5, 0.5],
      [0.5, 0.0, 0.0],
      [0.0, 0.5, 0.0],
      [0.0, 0.0, 0.5],
    ];
    return {
      name: "NaCl (Fm-3m, nacl.cif)",
      symbols: ["Na", "Na", "Na", "Na", "Cl", "Cl", "Cl", "Cl"],
      positions: frac.map((f) => [f[0] * a, f[1] * a, f[2] * a]),
      cell,
      pbc: [true, true, true],
    };
  }

  function buildDefaultSiCrystalJS() {
    const a = 5.4309;
    const cell = [
      [a, 0.0, 0.0],
      [0.0, a, 0.0],
      [0.0, 0.0, a],
    ];
    const frac = [
      [0.0, 0.0, 0.0],
      [0.0, 0.5, 0.5],
      [0.5, 0.0, 0.5],
      [0.5, 0.5, 0.0],
      [0.25, 0.25, 0.25],
      [0.25, 0.75, 0.75],
      [0.75, 0.25, 0.75],
      [0.75, 0.75, 0.25],
    ];
    return {
      name: "Si Diamond (Fd-3m, si_diamond.cif)",
      symbols: ["Si", "Si", "Si", "Si", "Si", "Si", "Si", "Si"],
      positions: frac.map((f) => [f[0] * a, f[1] * a, f[2] * a]),
      cell,
      pbc: [true, true, true],
    };
  }

  // Exact Nicholson / Oldham semi-integral Nernstian reversible 1e- CV curve
  function buildFerroceneCVDatasetJS() {
    const eStart = 0.05;
    const eVertex = 0.75;
    const eHalf = 0.400;
    const rtOverNf = (CODATA2022.boltzmann_ev_k * 298.15) / 1.0; // 0.0256927 V
    const nHalf = 90;
    const nTot = 2 * nHalf;
    const pot = new Array(nTot + 1);
    const thetaSurf = new Float64Array(nTot + 1);
    for (let i = 0; i <= nTot; i += 1) {
      const u = i <= nHalf ? i / nHalf : 2.0 - i / nHalf;
      const e = eStart + u * (eVertex - eStart);
      pot[i] = round2(e * 100) / 100;
      pot[i] = Number(e.toFixed(4));
      // Surface fraction oxidized f_Ox(E) = 1 / (1 + exp(-(E - E_1/2)/(RT/nF)))
      thetaSurf[i] = 1.0 / (1.0 + Math.exp(-(e - eHalf) / rtOverNf));
    }
    // Discrete Abel semi-derivative d^{1/2} f_Ox / dt^{1/2} giving exact ~59 mV Delta E_p
    const dt = (eVertex - eStart) / (nHalf * rtOverNf);
    const cur = new Array(nTot + 1);
    const scaleJ = 2.65;
    for (let k = 0; k <= nTot; k += 1) {
      if (k === 0) {
        cur[0] = 0.0;
        continue;
      }
      let sum = 0.0;
      for (let j = 1; j <= k; j += 1) {
        const df = thetaSurf[j] - thetaSurf[j - 1];
        const w = Math.sqrt(k - j + 1) - Math.sqrt(k - j);
        sum += df * w;
      }
      cur[k] = Number(((2.0 / Math.sqrt(Math.PI * dt)) * sum * scaleJ).toFixed(4));
    }
    return { potential: pot, current: cur, e_half: eHalf };
  }

  function getCurated2DDatasetsJS(optsInput) {
    const opts = optsInput || {};
    const activeStruct =
      opts.activeStructure &&
      opts.activeStructure.cell &&
      Array.isArray(opts.activeStructure.symbols) &&
      opts.activeStructure.symbols.length > 0
        ? opts.activeStructure
        : buildDefaultNaClCrystalJS();

    const xrdActive = computeXRDJS(activeStruct, {
      wavelength: opts.wavelength || CODATA2022.cu_kalpha1_angstrom,
      twoThetaRange: opts.twoThetaRange || [10.0, 90.0],
      fwhm: opts.fwhm || 0.38,
    });
    const xrdSi = computeXRDJS(buildDefaultSiCrystalJS(), {
      wavelength: CODATA2022.cu_kalpha1_angstrom,
      twoThetaRange: [10.0, 90.0],
      fwhm: 0.38,
    });

    // 2. Aspirin FT-IR vibrational peaks (cm^-1)
    const aspirinPeaks = [
      { position: 2955, intensity: 44, label: "O\u2013H acid" },
      { position: 1754, intensity: 98, label: "C=O ester" },
      { position: 1688, intensity: 92, label: "C=O acid" },
      { position: 1605, intensity: 64, label: "Ar C=C" },
      { position: 1483, intensity: 48, label: "" },
      { position: 1306, intensity: 76, label: "C\u2013O ester" },
      { position: 1186, intensity: 100, label: "C\u2013O\u2013C" },
      { position: 916, intensity: 40, label: "" },
      { position: 755, intensity: 58, label: "o-C\u2013H" },
    ];
    const irBroad = broadenSpectrumJS(aspirinPeaks, {
      xMin: 500,
      xMax: 3800,
      nPoints: 660,
      fwhm: 36.0,
      profile: "pseudo_voigt",
      eta: 0.55,
    });

    // 3. Ethanol 1H NMR (400 MHz, CDCl3)
    const ethanolMults = [
      { shift: 3.70, integral: 2.0, multiplicity: "q", j_hz: 7.0, label: "CH2 (2H, q)" },
      { shift: 2.61, integral: 1.0, multiplicity: "s", j_hz: 0.0, label: "OH (1H, s)" },
      { shift: 1.22, integral: 3.0, multiplicity: "t", j_hz: 7.0, label: "CH3 (3H, t)" },
    ];
    const nmrSolved = expandNMRMultipletJS(ethanolMults, {
      freqMHz: 400.0,
      ppmMin: -0.35,
      ppmMax: 4.55,
      lineWidthHz: 6.4,
      nPoints: 1800,
    });

    // 4. Oxidized Carbon C 1s XPS with inelastic Shirley step
    const xpsBe = Array.from(linspaceFloat64(281.5, 292.5, 221));
    const xpsCompSpecs = [
      { center: 284.8, amplitude: 8200.0, fwhm: 1.15, profile: "pseudo_voigt", label: "C\u2013C / C=C" },
      { center: 286.4, amplitude: 3150.0, fwhm: 1.22, profile: "pseudo_voigt", label: "C\u2013O" },
      { center: 288.8, amplitude: 1950.0, fwhm: 1.28, profile: "pseudo_voigt", label: "O\u2013C=O" },
    ];
    const xpsPure = broadenSpectrumJS(
      xpsCompSpecs.map((c) => ({ position: c.center, intensity: c.amplitude })),
      { xGrid: xpsBe, fwhm: 1.20, profile: "pseudo_voigt" }
    );
    const cumStep = cumulativeTrapezoidJS(xpsBe, xpsPure.y);
    const maxStep = Math.max(cumStep[cumStep.length - 1], 1.0);
    const xpsRawCounts = xpsBe.map((e, i) => {
      const baseStep = 950.0 + 1850.0 * (cumStep[i] / maxStep);
      const detRipple =
        38.0 * Math.sin(e * 5.7) + 22.0 * Math.cos(e * 11.3);
      return Number((baseStep + xpsPure.y[i] + detRipple).toFixed(2));
    });
    const xpsSolved = computeShirleyBackgroundJS(xpsBe, xpsRawCounts, {
      components: xpsCompSpecs,
      fwhm: 1.20,
    });

    // 5. Diamond Silicon Electronic Bands & DOS (aligned VBM = 0.0 eV, Eg = 1.12 eV)
    // Sampled from bundled si_qe_bands.dat & si_qe_dos.dat (EFermi = 6.25 eV)
    const siKDists = [
      0.0, 0.075, 0.15, 0.225, 0.30, 0.375, 0.45, 0.525, 0.60,
      0.675, 0.75, 0.825, 0.90, 0.975, 1.05, 1.125, 1.20,
    ];
    const siEf = 6.25;
    const siBandsRaw = [
      [-2.80, 3.50, 6.25, 6.25, 9.65, 9.85],
      [-3.18, 4.31, 6.18, 5.98, 9.05, 9.72],
      [-4.24, 5.03, 6.02, 5.82, 8.42, 9.48],
      [-5.72, 5.59, 5.82, 5.75, 7.86, 9.35],
      [-7.27, 5.92, 5.60, 5.78, 7.48, 9.30],
      [-8.51, 5.99, 5.44, 5.88, 7.37, 9.28],
      [-9.12, 5.78, 5.37, 6.00, 7.42, 9.25],
      [-9.20, 5.52, 5.35, 6.10, 7.52, 9.18],
      [-9.16, 5.35, 5.35, 6.10, 7.60, 9.02], // X
      [-8.65, 4.95, 5.20, 5.72, 7.85, 9.20],
      [-7.90, 4.55, 5.08, 5.38, 8.15, 9.45],
      [-7.20, 4.30, 5.02, 5.15, 8.35, 9.65], // W
      [-6.55, 4.48, 5.05, 5.12, 8.22, 9.52],
      [-5.95, 4.72, 5.10, 5.10, 8.05, 9.40], // L
      [-4.90, 4.42, 5.55, 5.55, 8.55, 9.55],
      [-3.70, 3.95, 5.98, 5.98, 9.12, 9.70],
      [-2.80, 3.50, 6.25, 6.25, 9.65, 9.85], // Gamma
    ];
    const siDosE = [
      -12.25, -11.5, -10.5, -9.5, -8.5, -7.5, -6.5, -5.5, -4.5, -3.5,
      -2.5, -1.5, -0.75, -0.25, 0.0, 0.5, 1.12, 1.55, 2.0, 2.5, 3.0, 3.5, 4.2, 5.0, 5.75,
    ];
    const siDosVal = [
      0.0, 0.18, 0.65, 0.96, 1.08, 1.28, 1.82, 1.85, 1.24, 1.48,
      2.12, 2.31, 1.62, 0.45, 0.0, 0.0, 0.0, 0.48, 1.14, 1.72, 1.95, 1.68, 1.25, 0.72, 0.24,
    ];

    // 6. Diamond Si Phonopy Dispersion (si_phonon_bands.yaml) & Si / Fe-C COHP
    const siPhononQ = [
      0.0, 0.082, 0.164, 0.246, 0.328, 0.410, 0.492, 0.574, 0.656,
      0.730, 0.804, 0.878, 0.952, 1.026, 1.100, 1.174,
    ];
    const siPhononFreqs = [
      [0.0, 0.0, 0.0, 15.53, 15.53, 15.53],
      [1.81, 1.81, 3.40, 15.05, 15.23, 15.23],
      [3.38, 3.38, 6.58, 14.12, 14.68, 14.68],
      [4.42, 4.42, 9.35, 13.08, 14.15, 14.15],
      [4.60, 4.60, 11.45, 12.42, 13.92, 13.92],
      [4.56, 4.56, 12.18, 12.18, 13.88, 13.88],
      [4.52, 4.52, 12.25, 12.25, 13.89, 13.89],
      [4.49, 4.49, 12.31, 12.31, 13.90, 13.90],
      [4.48, 4.48, 12.33, 12.33, 13.91, 13.91], // X
      [4.28, 4.65, 11.95, 12.48, 14.05, 14.12],
      [3.98, 4.82, 11.55, 12.72, 14.22, 14.32],
      [3.72, 4.62, 11.30, 12.98, 14.38, 14.48],
      [3.55, 4.18, 11.20, 13.22, 14.52, 14.58],
      [3.46, 3.76, 11.26, 13.42, 14.62, 14.65],
      [3.42, 3.50, 11.35, 13.55, 14.68, 14.69],
      [3.41, 3.41, 11.40, 13.60, 14.70, 14.70], // L
    ];

    const cohpE = [
      -10.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,
      -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5, 5.5,
    ];
    // Raw pCOHP (negative = bonding, positive = antibonding; plotted as -pCOHP)
    const feCCohpRaw = [
      -0.04, -0.14, -0.28, -0.46, -0.68, -0.82, -0.71, -0.52, -0.34, -0.16,
      -0.06, 0.02, 0.14, 0.31, 0.48, 0.56, 0.44, 0.29, 0.18, 0.07, 0.02,
    ];
    const siSiCohpRaw = [
      -0.31, -0.42, -0.38, -0.34, -0.48, -0.59, -0.50, -0.39, -0.31, -0.17,
      -0.08, 0.0, 0.0, 0.0, 0.14, 0.40, 0.53, 0.42, 0.26, 0.06, 0.01,
    ];

    // 7. Electrochemistry: Ferrocene CV + HER Tafel + LiFePO4 Battery V(Q) & dQ/dV
    const fcCv = buildFerroceneCVDatasetJS();
    const tafelJ = [0.05, 0.10, 0.25, 0.50, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0];
    const tafelEtaMv = tafelJ.map((j) =>
      Number((32.0 + 30.4 * Math.log10(j / 0.05)).toFixed(2))
    );
    const lfpQ = Array.from(linspaceFloat64(0.0, 165.0, 55));
    const lfpVDis = lfpQ.map((q) => {
      const u = q / 165.0;
      const sig1 = 0.22 / (1.0 + Math.exp((q - 6.0) / 2.2));
      const sig2 = 0.52 / (1.0 + Math.exp((158.0 - q) / 3.0));
      return Number((3.405 + sig1 - sig2 - 0.028 * u).toFixed(4));
    });
    const lfpVChg = lfpQ.map((q) => {
      const u = q / 165.0;
      const sig1 = 0.18 / (1.0 + Math.exp((q - 5.0) / 2.4));
      const sig2 = 0.44 / (1.0 + Math.exp((159.0 - q) / 3.2));
      return Number((3.455 - sig1 + sig2 + 0.026 * u).toFixed(4));
    });
    const lfpDqDv = computeDqDvJS(lfpVDis, lfpQ, 5);

    // 8. Thermodynamics & Catalysis: Cu Birch-Murnaghan EOS + Hull + Volcano + Si Defects
    const cuVolumes = [10.4, 10.8, 11.2, 11.5, 11.81, 12.15, 12.5, 12.9, 13.3];
    const cuB0Ev = 138.2 / CODATA2022.ev_per_a3_to_gpa;
    const cuEnergies = birchMurnaghanEnergyJS(cuVolumes, -3.724, 11.81, cuB0Ev, 4.90).map(
      (v) => Number(v.toFixed(6))
    );
    const cuEosFit = fitBirchMurnaghanJS(cuVolumes, cuEnergies, {
      energyBasis: "atom",
    });

    const hullComp = [0.0, 0.25, 0.333, 0.50, 0.50, 0.667, 0.75, 1.0];
    const hullE = [0.0, -0.26, -0.21, -0.44, -0.31, -0.36, -0.19, 0.0];
    const hullLabels = [
      "Ti",
      "Ti3O",
      "Ti2O*",
      "TiO",
      "TiO(m)",
      "TiO2",
      "TiO3*",
      "O2",
    ];

    const volcMetals = ["W", "Mo", "Co", "Ni", "Rh", "Ir", "Pt", "Pd", "Cu", "Au", "Ag"];
    const volcDG = [-0.42, -0.36, -0.25, -0.21, -0.11, -0.07, -0.03, -0.09, 0.14, 0.36, 0.44];
    const volcLogJ0 = [-4.3, -3.9, -3.1, -2.8, -1.7, -1.3, -0.85, -1.45, -2.6, -4.6, -5.2];

    const siDefects = {
      V_Si: [
        [2, 3.15],
        [1, 3.33],
        [0, 3.68],
        [-1, 4.28],
        [-2, 5.10],
      ],
      P_Si: [
        [1, 0.42],
        [0, 1.44],
      ],
    };

    // 9. SN2 Reaction / NEB Pathway from bundled sn2_neb.xyz
    const sn2Xi = [0.0, 0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.0];
    const sn2AbsE = [
      -920.4125, -920.3612, -920.1940, -919.8920, -919.5610,
      -919.8920, -920.1940, -920.3612, -920.4125,
    ];
    const sn2RelE = sn2AbsE.map((e) => Number((e - sn2AbsE[0]).toFixed(4)));

    // 10. Illustrative DFT vs. MLIP Formation-Energy Parity & Uncertainty (eV/atom)
    const parityTrue = [
      -3.42, -3.05, -2.74, -2.41, -2.08, -1.76, -1.45, -1.18,
      -0.92, -0.68, -0.45, -0.24, -0.08, 0.06, 0.19,
    ];
    const parityPred = [
      -3.38, -3.09, -2.70, -2.46, -2.03, -1.80, -1.42, -1.21,
      -0.88, -0.71, -0.42, -0.27, -0.05, 0.09, 0.16,
    ];
    const parityStd = [
      0.06, 0.05, 0.07, 0.06, 0.08, 0.05, 0.04, 0.06,
      0.05, 0.07, 0.05, 0.06, 0.04, 0.07, 0.08,
    ];

    const displayFormula =
      activeStruct && activeStruct.name
        ? String(activeStruct.name).split(/\s*\(/)[0].trim()
        : xrdActive.formula || "NaCl";
    const datasets = [
      {
        id: "xrd_live",
        family: "xrd_live",
        kind: "xrd",
        plot_type: "plot_xrd",
        name: `Live Powder XRD (${displayFormula})`,
        title: `Powder XRD (${displayFormula}, Cu K\u03b11)`,
        units: { x: "deg", y: "%" },
        provenance: "Kinematical Bragg + Cromer-Mann LA-3816 solver from active 3D crystal",
        scientific_notes:
          "Kinematical Bragg intensity I(hkl) = |F(hkl)|^2 * LP(theta) valid for randomly oriented crystallites; Cu Kalpha1 = 1.54059 A.",
        params: {
          wavelength: xrdActive.wavelength,
          two_theta_range: xrdActive.two_theta_range,
          fwhm: xrdActive.fwhm,
          label_peaks: 5,
        },
        data: xrdActive,
        variants: {
          nacl: xrdActive,
          si_diamond: xrdSi,
        },
      },
      {
        id: "spectrum_ir",
        family: "spectrum_ir",
        kind: "spectrum",
        plot_type: "plot_spectrum",
        name: "Aspirin FT-IR Spectrum",
        title: "Aspirin Vibrational FT-IR Spectrum",
        units: { x: "cm^-1", y: "Absorbance (rel.)" },
        provenance: "Diagnostic acetylsalicylic acid vibrational modes (ester & acid C=O)",
        scientific_notes:
          "Inverted wavenumber axis (4000 -> 500 cm^-1) following IUPAC IR convention with pseudo-Voigt broadening.",
        params: { fwhm: 36.0, profile: "pseudo_voigt", eta: 0.55, invert_x: true },
        data: {
          x: irBroad.x,
          y: irBroad.y,
          peaks: aspirinPeaks,
          modality: "ir",
          x_label: "Wavenumber (cm\u207b\u00b9)",
          y_label: "Relative Absorbance",
          invert_x: true,
        },
      },
      {
        id: "nmr_1h",
        family: "nmr_1h",
        kind: "nmr",
        plot_type: "plot_nmr",
        name: "Ethanol \u00b9H NMR (400 MHz)",
        title: "Ethanol \u00b9H NMR (400 MHz, CDCl\u2083)",
        units: { x: "ppm", y: "Intensity" },
        provenance: "First-order 3J_HH = 7.0 Hz Pascal multiplet expansion (CH2 quartet / CH3 triplet)",
        scientific_notes:
          "First-order weak-coupling regime (|Delta nu| >> J); chemical shift delta referenced to TMS at 0.00 ppm.",
        params: { spectrometer_mhz: 400.0, fwhm_ppm: nmrSolved.fwhm_ppm, invert_x: true },
        data: Object.assign(
          {
            resonances: ethanolMults,
            x_label: "Chemical Shift \u03b4 (ppm)",
            y_label: "Normalized Intensity",
          },
          nmrSolved
        ),
      },
      {
        id: "xps_core",
        family: "xps_core",
        kind: "xps",
        plot_type: "plot_xps",
        name: "Oxidized Carbon C 1s XPS",
        title: "C 1s Core-Level XPS (Shirley Background)",
        units: { x: "eV", y: "Counts" },
        provenance: "C 1s chemical-shift deconvolution (C-C 284.8, C-O 286.4, O-C=O 288.8 eV)",
        scientific_notes:
          "Iterative inelastic Shirley background proportional to integrated higher-kinetic-energy photoemission; inverted BE axis.",
        params: { background: "shirley", fwhm: 1.20, invert_x: true, show_residuals: true },
        data: Object.assign(
          {
            component_specs: xpsCompSpecs,
            x_label: "Binding Energy (eV)",
            y_label: "Intensity (counts)",
            invert_x: true,
          },
          xpsSolved
        ),
      },
      {
        id: "bands_dos",
        family: "bands_dos",
        kind: "bands_dos",
        plot_type: "plot_bands_dos",
        name: "Silicon Electronic Bands & DOS",
        title: "Diamond Si Electronic Bands & DOS",
        units: { x: "k-path", y: "eV" },
        provenance: "Derived from bundled si_qe_bands.dat & si_qe_dos.dat (VBM = 0.00 eV)",
        scientific_notes:
          "Kohn-Sham DFT eigenvalues shifted so VBM = 0.00 eV (indirect Gamma -> Delta/X fundamental gap).",
        params: { shift_fermi: true, ylim: [-6.0, 6.0] },
        data: {
          k_distances: siKDists,
          eigenvalues: [siBandsRaw],
          fermi_energy: siEf,
          k_ticks: [0.0, 0.60, 0.825, 0.975, 1.20],
          k_labels: ["\u0393", "X", "W", "L", "\u0393"],
          dos_energies: siDosE.map((e) => e + siEf),
          total_dos: siDosVal,
          dos_fermi_energy: siEf,
        },
      },
      {
        id: "cohp_phonons",
        family: "cohp_phonons",
        kind: "phonons",
        plot_type: "plot_phonon_bands",
        name: "Diamond Si Phonons & Bonding COHP",
        title: "Diamond Si Phonon Dispersion (\u0393\u2013X\u2013L)",
        units: { x: "q-path", y: "THz" },
        provenance: "Derived from bundled si_phonon_bands.yaml & si_cohp.lobster",
        scientific_notes:
          "Harmonic dynamical-matrix dispersion (omega >= 0 confirms local dynamical stability; omega < 0 denotes imaginary soft modes).",
        params: { unit: "THz", minus_cohp: true },
        data: {
          q_distances: siPhononQ,
          frequencies: siPhononFreqs,
          q_ticks: [0.0, 0.656, 1.174],
          q_labels: ["\u0393", "X", "L"],
          unit: "THz",
        },
        variants: {
          phonons: {
            kind: "phonons",
            plot_type: "plot_phonon_bands",
            title: "Diamond Si Phonon Dispersion (\u0393\u2013X\u2013L)",
            data: {
              q_distances: siPhononQ,
              frequencies: siPhononFreqs,
              q_ticks: [0.0, 0.656, 1.174],
              q_labels: ["\u0393", "X", "L"],
              unit: "THz",
            },
          },
          cohp: {
            kind: "cohp",
            plot_type: "plot_cohp",
            title: "Crystal Orbital Hamilton Population (-pCOHP)",
            data: {
              energies: cohpE,
              cohp: {
                "Fe\u2013C (1.92 \u00c5)": feCCohpRaw,
                "Si\u2013Si (2.35 \u00c5)": siSiCohpRaw,
              },
              icohp: {},
              interactions: ["Fe\u2013C (1.92 \u00c5)", "Si\u2013Si (2.35 \u00c5)"],
              fermi_energy: 0.0,
              is_coop: false,
              minus_cohp: true,
            },
          },
        },
      },
      {
        id: "electrochem",
        family: "electrochem",
        kind: "cv",
        plot_type: "plot_cyclic_voltammetry",
        name: "Electrochemistry (Fc/Fc\u207a CV, Tafel, LFP Battery)",
        title: "Ferrocene Fc/Fc\u207a Cyclic Voltammogram",
        units: { x: "V vs. RHE", y: "mA/cm\u00b2" },
        provenance: "Analytical 1e- Nernstian semi-integral diffusion CV + HER Tafel + LiFePO4 plateau",
        scientific_notes:
          "IUPAC voltammetry convention (positive potential right, anodic current positive); reversible 1e- couple yields Delta E_p ~ 59 mV at 298 K.",
        params: { convention: "iupac", annotate_peaks: true, show_e_half: true },
        data: fcCv,
        variants: {
          cv: {
            kind: "cv",
            plot_type: "plot_cyclic_voltammetry",
            title: "Ferrocene Fc/Fc\u207a Cyclic Voltammogram",
            data: fcCv,
          },
          tafel: {
            kind: "tafel",
            plot_type: "plot_tafel",
            title: "Acidic HER Tafel Kinetics",
            data: {
              overpotential: tafelEtaMv,
              current_density: tafelJ,
              unit: "mV",
            },
          },
          battery: {
            kind: "battery",
            plot_type: "plot_battery_profile",
            title: "LiFePO\u2084 Galvanostatic Charge / Discharge",
            data: {
              capacity: lfpQ,
              voltage: lfpVDis,
              charge_voltage: lfpVChg,
              capacity_unit: "mAh/g",
            },
          },
          dqdv: {
            kind: "dqdv",
            plot_type: "plot_dqdv",
            title: "LiFePO\u2084 Differential Capacity dQ/dV",
            data: {
              voltage: lfpVDis,
              capacity: lfpQ,
              v_grid: lfpDqDv.v,
              dqdv: lfpDqDv.dqdv,
              capacity_unit: "mAh/g",
            },
          },
        },
      },
      {
        id: "thermo_catalysis",
        family: "thermo_catalysis",
        kind: "eos",
        plot_type: "plot_eos",
        name: "Thermodynamics & Catalysis (Cu EOS, Hull, Volcano, Defects)",
        title: "fcc Cu 3rd-Order Birch\u2013Murnaghan EOS",
        units: { x: "\u00c5\u00b3/atom", y: "eV/atom" },
        provenance: "3rd-order Eulerian-strain Birch-Murnaghan EOS + binary hull + HER volcano + Si defects",
        scientific_notes:
          "3rd-order Birch-Murnaghan fit in Eulerian strain f_E = 0.5*((V0/V)^(2/3) - 1) converting B0 via 160.2176634 GPa*A^3/eV.",
        params: { energy_basis: "atom", fit_birch_murnaghan: true },
        data: {
          volumes: cuVolumes,
          energies: cuEnergies,
          energy_basis: "atom",
          fit: cuEosFit,
        },
        variants: {
          eos: {
            kind: "eos",
            plot_type: "plot_eos",
            title: "fcc Cu 3rd-Order Birch\u2013Murnaghan EOS",
            data: {
              volumes: cuVolumes,
              energies: cuEnergies,
              energy_basis: "atom",
              fit: cuEosFit,
            },
          },
          hull_2d: {
            kind: "hull_2d",
            plot_type: "plot_phase_diagram_2d",
            title: "Binary Formation-Energy Convex Hull",
            data: {
              compositions: hullComp,
              energies: hullE,
              labels: hullLabels,
              xlabel: "Mole Fraction x_O",
            },
          },
          volcano: {
            kind: "volcano",
            plot_type: "plot_volcano",
            title: "Sabatier HER Catalysis Volcano",
            data: {
              descriptors: volcDG,
              activities: volcLogJ0,
              labels: volcMetals,
              xlabel: "Adsorption Free Energy \u0394G_H* (eV)",
              ylabel: "log\u2081\u2080(j\u2080 / A cm\u207b\u00b2)",
            },
          },
          defect_formation: {
            kind: "defect_formation",
            plot_type: "plot_defect_formation",
            title: "Silicon Point-Defect Formation Energies",
            data: {
              defects: siDefects,
              band_gap: 1.12,
            },
          },
        },
      },
      {
        id: "reaction_neb",
        family: "reaction_neb",
        kind: "reaction_profile",
        plot_type: "plot_neb",
        name: "S_N2 Reaction Pathway (Cl\u207b + CH\u2083Cl)",
        title: "S_N2 Minimum-Energy Barrier (Cl\u207b + CH\u2083Cl)",
        units: { x: "\u03be", y: "eV" },
        provenance: "9-image reaction pathway derived directly from bundled sn2_neb.xyz",
        scientific_notes:
          "Symmetric Walden-inversion saddle point (TS) at xi = 0.50 with activation barrier Ea = +0.85 eV.",
        params: { unit: "eV", annotate_ts: true },
        data: {
          reaction_coord: sn2Xi,
          energies: sn2RelE,
          labels: ["Reactants", "", "", "", "TS", "", "", "", "Products"],
          unit: "eV",
          is_neb: true,
        },
      },
      {
        id: "mlip_parity",
        family: "mlip_parity",
        kind: "parity",
        plot_type: "plot_parity",
        name: "MLIP vs. DFT Parity & \u00b1\u03c3 Uncertainty",
        title: "Formation Energy Parity & Ensemble \u00b1\u03c3",
        units: { x: "eV/atom", y: "eV/atom" },
        provenance: "Illustrative validation sample with ensemble epistemic standard deviations",
        scientific_notes:
          "Straight y = x identity guide with 1-sigma ensemble error bars and exact MAE, RMSE, and R^2 summary metrics.",
        params: { unit: "eV/atom", show_metrics: true, show_uncertainty: true },
        data: {
          y_true: parityTrue,
          y_pred: parityPred,
          y_std: parityStd,
          unit: "eV/atom",
        },
      },
    ];

    const byId = {};
    for (const item of datasets) {
      byId[item.id] = item;
      byId[item.kind] = byId[item.kind] || item;
      datasets[item.id] = item;
      if (item.variants) {
        for (const [vKey, vVal] of Object.entries(item.variants)) {
          if (!byId[vKey]) {
            byId[vKey] = Object.assign({}, item, vVal, {
              id: vKey,
              parent_family: item.id,
            });
          }
        }
      }
    }
    byId.xrd = datasets[0];
    byId.ir = datasets[1];
    byId.nmr = datasets[2];
    byId.xps = datasets[3];
    byId.bands = datasets[4];
    byId.neb = datasets[8];
    byId.parity = datasets[9];
    Object.defineProperty(datasets, "byId", {
      value: byId,
      enumerable: false,
    });
    return datasets;
  }

  function getCurated2DDatasetJS(idInput, optsInput) {
    const catalog = getCurated2DDatasetsJS(optsInput);
    const key = String(idInput || "xrd_live").trim().toLowerCase();
    return catalog.byId[key] || catalog[0];
  }

  // ---------------------------------------------------------------------------
  // 4. Six-Pillar 2D Scene Layout Engine, Canvas Renderer & Standalone SVG
  // ---------------------------------------------------------------------------

  function escapeXml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function fmtSvg(num) {
    const v = Number(num);
    if (!Number.isFinite(v)) return "0";
    return (Math.round(v * 100) / 100).toString();
  }

  function deterministicNoise1D(idx, seed) {
    let h = (Math.imul(idx | 0, 374761393) + Math.imul(seed | 0, 668265263)) | 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    h = h ^ (h >>> 16);
    return ((h & 0x7fffffff) / 1073741823.5) - 1.0;
  }

  // Smooth long-wavelength (~100 px) hand drift orthogonal to segment tangent (Pillar 4)
  function sketchPolylinePx(pts, sketchScale, sketchLength, seedInput) {
    if (!pts || pts.length < 2 || !(sketchScale > 1e-4)) {
      return pts.map((p) => [p[0], p[1]]);
    }
    const waveLen = Math.max(65.0, Number(sketchLength || 100.0));
    const amp = 0.85 * Number(sketchScale);
    const seed = Number(seedInput || 17) | 0;

    // Subdivide long straight/sparse segments to ~14 px steps so long drift curves smoothly
    const dense = [[pts[0][0], pts[0][1]]];
    for (let i = 1; i < pts.length; i += 1) {
      const x0 = pts[i - 1][0];
      const y0 = pts[i - 1][1];
      const x1 = pts[i][0];
      const y1 = pts[i][1];
      const segLen = Math.hypot(x1 - x0, y1 - y0);
      const nSub = Math.max(1, Math.min(24, Math.ceil(segLen / 14.0)));
      for (let s = 1; s <= nSub; s += 1) {
        const t = s / nSub;
        dense.push([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]);
      }
    }

    const n = dense.length;
    const cumS = new Float64Array(n);
    for (let i = 1; i < n; i += 1) {
      cumS[i] =
        cumS[i - 1] +
        Math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1]);
    }
    const totalLen = cumS[n - 1];
    if (totalLen < 3.0) return dense;

    const out = new Array(n);
    for (let i = 0; i < n; i += 1) {
      const s = cumS[i];
      const u = s / waveLen;
      const k0 = Math.floor(u);
      const frac = u - k0;
      const smooth = frac * frac * (3.0 - 2.0 * frac);
      const n0 = deterministicNoise1D(k0, seed);
      const n1 = deterministicNoise1D(k0 + 1, seed);
      // Taper endpoints slightly so curve endpoints still land cleanly on data anchors
      const edgeTaper = Math.min(1.0, s / 12.0, (totalLen - s) / 12.0);
      const offset = amp * (n0 + (n1 - n0) * smooth) * Math.max(0.2, edgeTaper);

      const iPrev = Math.max(0, i - 1);
      const iNext = Math.min(n - 1, i + 1);
      const tx = dense[iNext][0] - dense[iPrev][0];
      const ty = dense[iNext][1] - dense[iPrev][1];
      const tNorm = Math.hypot(tx, ty);
      const nx = tNorm > 1e-9 ? -ty / tNorm : 0.0;
      const ny = tNorm > 1e-9 ? tx / tNorm : 1.0;
      out[i] = [dense[i][0] + nx * offset, dense[i][1] + ny * offset];
    }
    return out;
  }

  function computeNiceTicksJS(minVal, maxVal, targetCount) {
    let lo = Number(minVal);
    let hi = Number(maxVal);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      lo = 0.0;
      hi = 1.0;
    }
    if (Math.abs(hi - lo) < 1e-12) {
      lo -= 0.5;
      hi += 0.5;
    }
    if (lo > hi) {
      const t = lo;
      lo = hi;
      hi = t;
    }
    const count = Math.max(2, Number(targetCount || 5));
    const rawStep = (hi - lo) / count;
    const mag = Math.pow(10.0, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let step;
    if (norm <= 1.2) step = 1.0 * mag;
    else if (norm <= 2.4) step = 2.0 * mag;
    else if (norm <= 3.5) step = 2.5 * mag;
    else if (norm <= 6.5) step = 5.0 * mag;
    else step = 10.0 * mag;

    const first = Math.ceil((lo - 1e-12) / step) * step;
    const ticks = [];
    for (let v = first; v <= hi + 1e-9 * step && ticks.length < 24; v += step) {
      const cleanV = Math.abs(v) < 1e-12 * step ? 0.0 : Number(v.toPrecision(10));
      if (cleanV >= lo - 1e-8 * (hi - lo) && cleanV <= hi + 1e-8 * (hi - lo)) {
        ticks.push(cleanV);
      }
    }
    const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step)) + (norm > 2.0 && norm <= 3.5 ? 1 : 0)));
    const labels = ticks.map((v) =>
      Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-3)
        ? v.toExponential(1)
        : v.toFixed(decimals).replace(/\.0+$/, (m) => (decimals === 0 ? "" : m.length > 2 ? ".0" : ""))
    );
    return { ticks, labels, step };
  }

  function estimateTextWidthPx(text, fontSizePx) {
    const str = String(text || "");
    const lines = str.split("\n");
    let maxW = 0;
    for (const ln of lines) {
      maxW = Math.max(maxW, ln.length * fontSizePx * 0.54);
    }
    return Math.max(fontSizePx * 0.9, maxW);
  }

  function createPanelMapper(box, xLim, yLim, invertX, invertY) {
    const x0 = Number(xLim[0]);
    const x1 = Number(xLim[1]);
    const y0 = Number(yLim[0]);
    const y1 = Number(yLim[1]);
    const xSpan = Math.abs(x1 - x0) > 1e-12 ? x1 - x0 : 1.0;
    const ySpan = Math.abs(y1 - y0) > 1e-12 ? y1 - y0 : 1.0;
    const toPx = (dx, dy) => {
      const ux = (Number(dx) - x0) / xSpan;
      const uy = (Number(dy) - y0) / ySpan;
      const px = invertX
        ? box.x + (1.0 - ux) * box.w
        : box.x + ux * box.w;
      const py = invertY
        ? box.y + uy * box.h
        : box.y + (1.0 - uy) * box.h;
      return [px, py];
    };
    const toData = (px, py) => {
      const ux = invertX
        ? 1.0 - (Number(px) - box.x) / Math.max(box.w, 1.0)
        : (Number(px) - box.x) / Math.max(box.w, 1.0);
      const uy = invertY
        ? (Number(py) - box.y) / Math.max(box.h, 1.0)
        : 1.0 - (Number(py) - box.y) / Math.max(box.h, 1.0);
      return [x0 + ux * xSpan, y0 + uy * ySpan];
    };
    return { box, xLim: [x0, x1], yLim: [y0, y1], invertX: Boolean(invertX), invertY: Boolean(invertY), toPx, toData };
  }

  // Pillar 3: Outward-normal & 2D halo anti-collision placement with sw.leader ticks
  function resolvePanelAnnotationsPx(rawAnns, panelBox, fontSizePx) {
    const placed = [];
    for (const ann of rawAnns) {
      const fs = Number(ann.fontSize || fontSizePx * 0.84);
      const lines = String(ann.text || "").split("\n");
      const padX = Number(ann.padX != null ? ann.padX : 5.0);
      const padY = Number(ann.padY != null ? ann.padY : 3.0);
      const w = estimateTextWidthPx(ann.text, fs) + 2.0 * padX;
      const lineH = fs * 1.18;
      const h = lines.length * lineH + 2.0 * padY;

      let cx;
      let cy;
      if (ann.axesFrac) {
        const fx = Number(ann.axesFrac[0]);
        const fy = Number(ann.axesFrac[1]);
        const baseX = panelBox.x + fx * panelBox.w;
        const baseY = panelBox.y + (1.0 - fy) * panelBox.h;
        cx =
          ann.ha === "left"
            ? baseX + 0.5 * w
            : ann.ha === "right"
            ? baseX - 0.5 * w
            : baseX;
        cy =
          ann.va === "top"
            ? baseY + 0.5 * h
            : ann.va === "bottom"
            ? baseY - 0.5 * h
            : baseY;
      } else {
        cx = ann.anchorPx[0] + Number(ann.dxPx || 0);
        cy = ann.anchorPx[1] + Number(ann.dyPx || 0);
      }

      // Clamp within panelBox with 4 px margin
      const minCx = panelBox.x + 0.5 * w + 4.0;
      const maxCx = panelBox.x + panelBox.w - 0.5 * w - 4.0;
      const minCy = panelBox.y + 0.5 * h + 4.0;
      const maxCy = panelBox.y + panelBox.h - 0.5 * h - 4.0;
      if (minCx <= maxCx) cx = clamp(cx, minCx, maxCx);
      if (minCy <= maxCy) cy = clamp(cy, minCy, maxCy);

      // Iterative 2D vertical + horizontal nudge to eliminate halo overlaps
      if (!ann.fixedBox) {
        for (let pass = 0; pass < 18; pass += 1) {
          let hit = false;
          for (const prev of placed) {
            const padClearX = 4.5;
            const padClearY = 3.5;
            const overlapX = 0.5 * (w + prev.w) + padClearX - Math.abs(cx - prev.cx);
            const overlapY = 0.5 * (h + prev.h) + padClearY - Math.abs(cy - prev.cy);
            if (overlapX > 0 && overlapY > 0) {
              hit = true;
              if (overlapX < overlapY * 1.15) {
                const dirX = cx < prev.cx ? -1.0 : cx > prev.cx ? 1.0 : pass % 2 === 0 ? -1.0 : 1.0;
                cx += dirX * (overlapX + 2.0);
              } else {
                const canGoUp = cy - (overlapY + 2.0) >= minCy;
                const dirY =
                  ann.preferUpward && canGoUp
                    ? -1.0
                    : cy <= prev.cy
                    ? -1.0
                    : 1.0;
                cy += dirY * (overlapY + 2.0);
              }
              if (minCx <= maxCx) cx = clamp(cx, minCx, maxCx);
              if (minCy <= maxCy) cy = clamp(cy, minCy, maxCy);
            }
          }
          if (!hit) break;
        }
      }

      let leader = null;
      if (ann.anchorPx && !ann.axesFrac) {
        const dist = Math.hypot(cx - ann.anchorPx[0], cy - ann.anchorPx[1]);
        if (ann.drawLeader || dist > 0.5 * Math.max(w, h) + 8.0) {
          const dx = ann.anchorPx[0] - cx;
          const dy = ann.anchorPx[1] - cy;
          const d = Math.max(Math.hypot(dx, dy), 1e-6);
          const edgeDist = Math.min(0.5 * w / Math.max(Math.abs(dx / d), 0.15), 0.5 * h / Math.max(Math.abs(dy / d), 0.15));
          const sx = cx + (dx / d) * Math.min(edgeDist, d * 0.65);
          const sy = cy + (dy / d) * Math.min(edgeDist, d * 0.65);
          const ex = ann.anchorPx[0] - (dx / d) * 3.0;
          const ey = ann.anchorPx[1] - (dy / d) * 3.0;
          if (Math.hypot(ex - sx, ey - sy) > 3.0) {
            leader = [
              [sx, sy],
              [ex, ey],
            ];
          }
        }
      }

      placed.push({
        text: String(ann.text || ""),
        lines,
        cx,
        cy,
        w,
        h,
        x: cx - 0.5 * w,
        y: cy - 0.5 * h,
        fontSize: fs,
        lineHeight: lineH,
        boxed: Boolean(ann.boxed),
        leader,
      });
    }
    return placed;
  }

  function arrayMinMax(arr, fallbackLo, fallbackHi) {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < arr.length; i += 1) {
      const v = Number(arr[i]);
      if (Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      return [fallbackLo, fallbackHi];
    }
    return [lo, hi];
  }

  function interp1DLinear(xTarget, xSorted, ySorted) {
    const n = xSorted.length;
    if (n === 0) return 0.0;
    if (xTarget <= xSorted[0]) return ySorted[0];
    if (xTarget >= xSorted[n - 1]) return ySorted[n - 1];
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xSorted[mid] <= xTarget) lo = mid;
      else hi = mid;
    }
    const span = Math.max(xSorted[hi] - xSorted[lo], 1e-12);
    const t = (xTarget - xSorted[lo]) / span;
    return ySorted[lo] + t * (ySorted[hi] - ySorted[lo]);
  }

  function normalizeSceneInputJS(datasetOrScene, opts) {
    const raw = datasetOrScene || getCurated2DDatasetJS("xrd_live", opts);
    const hasOptTitle = opts && opts.title !== undefined && opts.title !== null;
    if (
      raw &&
      raw.rawDataset &&
      raw.rawDataset.kind &&
      raw.rawDataset.data &&
      typeof raw.rawDataset.data === "object"
    ) {
      return normalizeSceneInputJS(
        Object.assign({}, raw.rawDataset, {
          title:
            raw.title !== undefined && raw.title !== null
              ? raw.title
              : raw.rawDataset.title || raw.rawDataset.name,
          params: Object.assign({}, raw.rawDataset.params || {}, raw.params || {}),
        }),
        opts
      );
    }
    if (raw.kind && raw.data && typeof raw.data === "object") {
      return {
        kind: String(raw.kind).toLowerCase(),
        plot_type: String(raw.plot_type || defaultPlotTypeForKind(raw.kind)),
        title: String(
          hasOptTitle
            ? opts.title
            : raw.title !== undefined && raw.title !== null
            ? raw.title
            : raw.name || ""
        ),
        params: Object.assign({}, raw.params || {}, (opts && opts.params) || {}),
        data: raw.data,
        units: raw.units || {},
      };
    }
    // Raw solver outputs
    if (Array.isArray(raw.x) && Array.isArray(raw.y)) {
      const k = String(raw.kind || (raw.multiplets ? "nmr" : "spectrum")).toLowerCase();
      return {
        kind: k,
        plot_type: defaultPlotTypeForKind(k),
        title: String(hasOptTitle ? opts.title : raw.title || ""),
        params: Object.assign({}, opts || {}),
        data: raw,
        units: {},
      };
    }
    if (Array.isArray(raw.bindingEnergy) || Array.isArray(raw.binding_energy)) {
      return {
        kind: "xps",
        plot_type: "plot_xps",
        title: String((opts && opts.title) || "XPS Core-Level Spectrum"),
        params: Object.assign({}, opts || {}),
        data: raw,
        units: { x: "eV", y: "Counts" },
      };
    }
    if (raw.v0 != null && Array.isArray(raw.v_fit)) {
      return {
        kind: "eos",
        plot_type: "plot_eos",
        title: String((opts && opts.title) || "Birch\u2013Murnaghan EOS"),
        params: Object.assign({}, opts || {}),
        data: { volumes: raw.v_fit, energies: raw.e_fit, fit: raw },
        units: { x: "\u00c5\u00b3", y: "eV" },
      };
    }
    if (Array.isArray(raw.frameIndex) || Array.isArray(raw.rmsdA)) {
      return {
        kind: "md_timeseries",
        plot_type: "plot_md_timeseries",
        title: String((opts && opts.title) || "Trajectory Metrics"),
        params: Object.assign({}, opts || {}),
        data: raw,
        units: {},
      };
    }
    return normalizeSceneInputJS(getCurated2DDatasetJS("xrd_live", opts), opts);
  }

  function defaultPlotTypeForKind(kind) {
    const map = {
      xrd: "plot_xrd",
      spectrum: "plot_spectrum",
      nmr: "plot_nmr",
      xps: "plot_xps",
      bands: "plot_bands",
      dos: "plot_dos",
      bands_dos: "plot_bands_dos",
      cohp: "plot_cohp",
      phonons: "plot_phonon_bands",
      cv: "plot_cyclic_voltammetry",
      tafel: "plot_tafel",
      battery: "plot_battery_profile",
      dqdv: "plot_dqdv",
      hull_2d: "plot_phase_diagram_2d",
      ternary: "plot_ternary_phase_diagram",
      eos: "plot_eos",
      volcano: "plot_volcano",
      defect_formation: "plot_defect_formation",
      reaction_profile: "plot_neb",
      neb: "plot_neb",
      md_timeseries: "plot_md_timeseries",
      trajectory: "plot_md_timeseries",
      rdf: "plot_rdf",
      parity: "plot_parity",
    };
    return map[String(kind || "spectrum").toLowerCase()] || "plot_spectrum";
  }

  function createEmptyPanelSpec(id, box, xLim, yLim, invertX, invertY) {
    const mapper = createPanelMapper(box, xLim, yLim, invertX, invertY);
    return {
      id,
      box,
      mapper,
      xLabel: "x",
      yLabel: "y",
      hideYLabels: false,
      customXTicks: null,
      fills: [],
      guides: [],
      sticks: [],
      overlays: [],
      primaries: [],
      markers: [],
      rawAnnotations: [],
      annotations: [],
      legendItems: [],
      seekPointsPx: [],
    };
  }

  function buildPolyFillPx(mapper, xs, yLowArrOrVal, yHighArr) {
    const n = xs.length;
    if (n < 2) return null;
    const pts = [];
    for (let i = 0; i < n; i += 1) {
      pts.push(mapper.toPx(xs[i], yHighArr[i]));
    }
    for (let i = n - 1; i >= 0; i -= 1) {
      const yLo = Array.isArray(yLowArrOrVal) ? yLowArrOrVal[i] : Number(yLowArrOrVal);
      pts.push(mapper.toPx(xs[i], yLo));
    }
    return pts;
  }

  function layoutPlot2DSceneJS(datasetOrScene, optsInput) {
    const opts = Object.assign({ width: 680, height: 440 }, optsInput || {});
    const width = Math.max(220, Math.round(Number(opts.width || 680)));
    const height = Math.max(160, Math.round(Number(opts.height || 440)));
    const themeCtx = resolvePlotThemeJS(opts);
    const scene = normalizeSceneInputJS(datasetOrScene, opts);
    const kind = scene.kind;
    const d = scene.data || {};
    const params = Object.assign({}, scene.params || {}, opts.params || {});
    const c0 = themeCtx.seriesColors[0];
    const c1 = themeCtx.seriesColors[1];
    const c2 = themeCtx.seriesColors[2];
    const c3 = themeCtx.seriesColors[3];
    const c4 = themeCtx.seriesColors[4];

    const padLeft = Math.round(clamp(width * 0.115, 52, 74));
    const padRight = Math.round(clamp(width * 0.045, 18, 30));
    const padTop = scene.title ? Math.round(clamp(height * 0.115, 36, 48)) : 20;
    const padBot = Math.round(clamp(height * 0.135, 44, 56));
    const innerW = Math.max(100, width - padLeft - padRight);
    const innerH = Math.max(80, height - padTop - padBot);

    const panels = [];
    let summaryMetricText = "";

    // Special two-panel synchronized layout for Electronic Bands + DOS
    if (kind === "bands_dos") {
      const gapPx = Math.round(clamp(innerW * 0.035, 12, 22));
      const wBands = Math.round((innerW - gapPx) * 0.69);
      const wDos = innerW - gapPx - wBands;
      const boxB = { x: padLeft, y: padTop, w: wBands, h: innerH };
      const boxD = { x: padLeft + wBands + gapPx, y: padTop, w: wDos, h: innerH };

      const shiftFermi = params.shift_fermi !== false;
      const ef = Number(
        params.fermi_energy != null
          ? params.fermi_energy
          : d.fermi_energy != null
          ? d.fermi_energy
          : 0.0
      );
      const yLim = Array.isArray(params.ylim) ? params.ylim : [-6.0, 6.0];
      const kDist = d.k_distances || [0.0, 1.0];
      const kLim = [kDist[0], kDist[kDist.length - 1]];
      const pBands = createEmptyPanelSpec("bands", boxB, kLim, yLim, false, false);
      pBands.xLabel = "Wavevector Path";
      pBands.yLabel = shiftFermi ? "E \u2212 E_F (eV)" : "Energy (eV)";

      const eRef = shiftFermi ? 0.0 : ef;
      pBands.guides.push({
        p0: pBands.mapper.toPx(kLim[0], eRef),
        p1: pBands.mapper.toPx(kLim[1], eRef),
        color: themeCtx.guide,
        dash: [5, 4],
      });

      if (Array.isArray(d.k_ticks) && Array.isArray(d.k_labels) && d.k_ticks.length === d.k_labels.length) {
        pBands.customXTicks = { ticks: d.k_ticks, labels: d.k_labels };
        for (const tk of d.k_ticks) {
          pBands.guides.push({
            p0: pBands.mapper.toPx(tk, yLim[0]),
            p1: pBands.mapper.toPx(tk, yLim[1]),
            color: themeCtx.ink,
            alpha: 0.35,
            dash: [],
          });
        }
      }

      const eig3d = Array.isArray(d.eigenvalues[0][0]) ? d.eigenvalues : [d.eigenvalues];
      let vbm = -Infinity;
      let cbm = Infinity;
      for (let s = 0; s < eig3d.length; s += 1) {
        const spinBlock = eig3d[s];
        const nB = spinBlock[0] ? spinBlock[0].length : 0;
        const col = s === 0 ? c0 : c1;
        for (let ib = 0; ib < nB; ib += 1) {
          const pts = [];
          for (let ik = 0; ik < kDist.length; ik += 1) {
            const eVal = Number(spinBlock[ik][ib]) - (shiftFermi ? ef : 0.0);
            if (eVal <= eRef + 1e-4 && eVal > vbm) vbm = eVal;
            if (eVal > eRef + 1e-4 && eVal < cbm) cbm = eVal;
            pts.push(pBands.mapper.toPx(kDist[ik], eVal));
          }
          pBands.primaries.push({
            points: sketchPolylinePx(pts, themeCtx.sketchScale, themeCtx.sketchLength, 31 + ib * 7 + s),
            color: col,
          });
        }
      }
      if (Number.isFinite(vbm) && Number.isFinite(cbm) && cbm > vbm + 0.05) {
        const gapEv = cbm - vbm;
        summaryMetricText = `Band gap Eg = ${gapEv.toFixed(2)} eV`;
        pBands.rawAnnotations.push({
          axesFrac: [0.04, 0.93],
          ha: "left",
          va: "top",
          text: `Eg = ${gapEv.toFixed(2)} eV`,
          boxed: true,
        });
      }

      const dosE = (d.dos_energies || d.energies || [-6, 0, 6]).map(
        (e) => Number(e) - (shiftFermi ? Number(d.dos_fermi_energy != null ? d.dos_fermi_energy : ef) : 0.0)
      );
      const dosY = (d.total_dos || [0, 0, 0]).map(Number);
      let maxDos = 0.5;
      for (let i = 0; i < dosE.length; i += 1) {
        if (dosE[i] >= yLim[0] && dosE[i] <= yLim[1] && dosY[i] > maxDos) {
          maxDos = dosY[i];
        }
      }
      const dLim = [0.0, maxDos * 1.15];
      const pDos = createEmptyPanelSpec("dos", boxD, dLim, yLim, false, false);
      pDos.xLabel = "DOS (st./eV)";
      pDos.yLabel = "";
      pDos.hideYLabels = true;
      pDos.guides.push({
        p0: pDos.mapper.toPx(dLim[0], eRef),
        p1: pDos.mapper.toPx(dLim[1], eRef),
        color: themeCtx.guide,
        dash: [5, 4],
      });
      const dosFillPts = [];
      const dosCurvePts = [];
      const clippedDos = [];
      for (let i = 0; i < dosE.length; i += 1) {
        if (dosE[i] >= yLim[0] && dosE[i] <= yLim[1]) {
          clippedDos.push([dosE[i], dosY[i]]);
        }
      }
      if (dosE.length >= 2) {
        if (!clippedDos.length || clippedDos[0][0] > yLim[0] + 1e-6) {
          clippedDos.unshift([yLim[0], interp1DLinear(yLim[0], dosE, dosY)]);
        }
        if (clippedDos[clippedDos.length - 1][0] < yLim[1] - 1e-6) {
          clippedDos.push([yLim[1], interp1DLinear(yLim[1], dosE, dosY)]);
        }
      }
      for (let i = 0; i < clippedDos.length; i += 1) {
        dosCurvePts.push(pDos.mapper.toPx(clippedDos[i][1], clippedDos[i][0]));
        dosFillPts.push(pDos.mapper.toPx(clippedDos[i][1], clippedDos[i][0]));
      }
      for (let i = clippedDos.length - 1; i >= 0; i -= 1) {
        dosFillPts.push(pDos.mapper.toPx(0.0, clippedDos[i][0]));
      }
      pDos.fills.push({ points: dosFillPts, color: c2, alpha: 0.24 });
      pDos.primaries.push({
        points: sketchPolylinePx(dosCurvePts, themeCtx.sketchScale, themeCtx.sketchLength, 89),
        color: c0,
      });

      panels.push(pBands, pDos);
    } else {
      const box = { x: padLeft, y: padTop, w: innerW, h: innerH };
      const forceInvertX =
        opts.invertX != null
          ? Boolean(opts.invertX)
          : params.invert_x != null
          ? Boolean(params.invert_x)
          : d.invert_x != null
          ? Boolean(d.invert_x)
          : kind === "nmr" || kind === "xps" || (kind === "spectrum" && d.modality === "ir");

      if (kind === "xrd" || kind === "spectrum" || kind === "rdf") {
        let rawX = d.x || d.two_theta || d.r;
        let rawY = d.y || d.intensity || d.g_r;
        if ((!Array.isArray(rawX) || !Array.isArray(rawY)) && Array.isArray(d.peaks) && d.peaks.length) {
          const bRes = broadenSpectrumJS(d.peaks, {
            fwhm: Number(d.fwhm || params.fwhm || (kind === "xrd" ? 0.55 : 18.0)),
            profile: String(d.profile || params.profile || "lorentzian"),
            xRange: kind === "xrd" && Array.isArray(d.two_theta_range) ? d.two_theta_range : undefined,
          });
          rawX = bRes.x;
          rawY = bRes.y;
        }
        const xs = (rawX || [0, 1]).map(Number);
        const ys = (rawY || [0, 1]).map(Number);
        const [xMin, xMax] =
          kind === "xrd" && Array.isArray(d.two_theta_range)
            ? d.two_theta_range
            : arrayMinMax(xs, 0.0, 100.0);
        const [yLoRaw, yHiRaw] = arrayMinMax(ys, 0.0, 100.0);
        const yMin = Math.min(0.0, yLoRaw);
        const yMax = kind === "xrd" ? Math.max(118.0, yHiRaw * 1.18) : Math.max(yHiRaw * 1.28, yMin + 1.0);
        const panel = createEmptyPanelSpec("main", box, [xMin, xMax], [yMin, yMax], forceInvertX, false);
        panel.xLabel = String(
          opts.xLabel || d.x_label || (kind === "xrd" ? "2\u03b8 (deg)" : kind === "rdf" ? "r (\u00c5)" : "x")
        );
        panel.yLabel = String(
          opts.yLabel ||
            d.y_label ||
            (kind === "xrd" ? "Relative Intensity (%)" : kind === "rdf" ? "g(r)" : "Intensity (rel.)")
        );

        if (kind === "rdf") {
          panel.guides.push({
            p0: panel.mapper.toPx(xMin, 1.0),
            p1: panel.mapper.toPx(xMax, 1.0),
            color: themeCtx.guide,
            dash: [5, 4],
          });
        }

        const fillPts = buildPolyFillPx(panel.mapper, xs, 0.0, ys);
        if (fillPts && params.fill_under !== false) {
          panel.fills.push({ points: fillPts, color: c0, alpha: 0.18 });
        }

        const peaks = Array.isArray(d.peaks) ? d.peaks : [];
        let maxStick = 0.0;
        for (const pk of peaks) {
          if (Number(pk.intensity) > maxStick) maxStick = Number(pk.intensity);
        }
        const stickScale =
          kind === "xrd" || maxStick <= 0
            ? 1.0
            : (0.92 * Math.max(yHiRaw, 1.0)) / maxStick;

        // Pillar 5: Spectral sticks behind primary curve
        if (params.show_sticks !== false && peaks.length > 0) {
          for (const pk of peaks) {
            const pos = Number(pk.position != null ? pk.position : pk.two_theta);
            const hVal = Number(pk.intensity) * stickScale;
            panel.sticks.push({
              p0: panel.mapper.toPx(pos, 0.0),
              p1: panel.mapper.toPx(pos, hVal),
              color: c1,
              alpha: 0.72,
            });
          }
        }

        const curvePts = xs.map((xv, i) => panel.mapper.toPx(xv, ys[i]));
        panel.primaries.push({
          points: sketchPolylinePx(curvePts, themeCtx.sketchScale, themeCtx.sketchLength, 19),
          color: c0,
        });

        if (Array.isArray(d.extra_series)) {
          d.extra_series.forEach((ser, sIdx) => {
            const col = themeCtx.seriesColors[(sIdx + 1) % themeCtx.seriesColors.length];
            const pts = xs.map((xv, i) => panel.mapper.toPx(xv, Number(ser.y[i])));
            panel.overlays.push({
              points: sketchPolylinePx(pts, themeCtx.sketchScale, themeCtx.sketchLength, 41 + sIdx),
              color: col,
            });
            panel.legendItems.push({ label: ser.label, color: col });
          });
        }

        // Annotate top prominent peaks in ink with outward-normal clearance & halos
        const maxLabelPeaks = Number(
          params.label_peaks != null
            ? params.label_peaks
            : params.annotate_peaks != null
            ? params.annotate_peaks
            : 5
        );
        if (peaks.length > 0 && maxLabelPeaks > 0) {
          const sortedPks = peaks
            .slice()
            .sort((a, b) => Number(b.intensity) - Number(a.intensity))
            .slice(0, maxLabelPeaks);
          for (const pk of sortedPks) {
            const pos = Number(pk.position != null ? pk.position : pk.two_theta);
            const curveY = interp1DLinear(pos, xs, ys);
            const topVal = Math.max(curveY, Number(pk.intensity) * stickScale);
            const anchor = panel.mapper.toPx(pos, topVal);
            const tag = pk.label
              ? String(pk.label)
              : `${pos.toFixed(kind === "xrd" ? 1 : 0)}`;
            panel.rawAnnotations.push({
              anchorPx: anchor,
              dxPx: 0,
              dyPx: -22,
              text: tag,
              drawLeader: true,
              preferUpward: true,
            });
          }
          const strongest = sortedPks[0];
          summaryMetricText = `Strongest peak ${strongest.label || ""} at ${Number(
            strongest.position != null ? strongest.position : strongest.two_theta
          ).toFixed(2)}`;
        }
        panels.push(panel);
      } else if (kind === "nmr") {
        const synthRes =
          !Array.isArray(d.resonances) &&
          !Array.isArray(d.multiplets) &&
          Array.isArray(d.shifts_ppm || d.shifts)
            ? (d.shifts_ppm || d.shifts).map((sh, idx) => ({
                shift: Number(sh),
                j_hz: Array.isArray(d.couplings_hz) ? d.couplings_hz[idx] : 0.0,
                multiplicity: Array.isArray(d.multiplicities) ? d.multiplicities[idx] : "s",
                integral: Array.isArray(d.integrals) ? Number(d.integrals[idx]) : 1.0,
                label: Array.isArray(d.labels) ? d.labels[idx] : "",
              }))
            : null;
        const nmrData =
          Array.isArray(d.x) && Array.isArray(d.y)
            ? d
            : expandNMRMultipletJS(
                d.resonances || d.multiplets || synthRes || [],
                Object.assign({ freqMHz: d.spectrometer_mhz || 400.0 }, params)
              );
        const xs = nmrData.x.map(Number);
        const ys = nmrData.y.map(Number);
        const [loP, hiP] = Array.isArray(nmrData.ppm_range)
          ? nmrData.ppm_range
          : arrayMinMax(xs, -0.3, 5.0);
        const [, yMaxRaw] = arrayMinMax(ys, 0.0, 1.0);
        const yMax = Math.max(yMaxRaw, 1e-6);
        const panel = createEmptyPanelSpec(
          "nmr",
          box,
          [loP, hiP],
          [-0.08 * yMax, 1.42 * yMax],
          forceInvertX,
          false
        );
        panel.xLabel = String(d.x_label || "Chemical Shift \u03b4 (ppm)");
        panel.yLabel = String(d.y_label || "Normalized Intensity");

        // TMS 0.00 ppm straight guide
        if (loP <= 0.0 && 0.0 <= hiP) {
          panel.guides.push({
            p0: panel.mapper.toPx(0.0, 0.0),
            p1: panel.mapper.toPx(0.0, 0.55 * yMax),
            color: themeCtx.guide,
            dash: [4, 3],
          });
          panel.rawAnnotations.push({
            anchorPx: panel.mapper.toPx(0.0, 0.55 * yMax),
            dxPx: 0,
            dyPx: -11,
            text: "TMS",
          });
        }

        // Sticks behind curve
        const sticks = Array.isArray(nmrData.sticks) ? nmrData.sticks : [];
        let maxW = 1e-9;
        for (const st of sticks) {
          if (Number(st.intensity) > maxW) maxW = Number(st.intensity);
        }
        for (const st of sticks) {
          panel.sticks.push({
            p0: panel.mapper.toPx(st.position, 0.0),
            p1: panel.mapper.toPx(st.position, (Number(st.intensity) / maxW) * 0.82 * yMax),
            color: c1,
            alpha: 0.60,
          });
        }

        // Normalized integral step trace
        const showIntegral =
          params.show_integrals != null
            ? Boolean(params.show_integrals)
            : d.show_integrals !== false;
        if (showIntegral && Array.isArray(nmrData.integral) && nmrData.integral.length === xs.length) {
          const totH = Math.max(Number(nmrData.total_protons || 1.0), 1.0);
          const intPts = xs.map((xv, i) =>
            panel.mapper.toPx(xv, (0.14 + 0.72 * (Number(nmrData.integral[i]) / totH)) * yMax)
          );
          panel.overlays.push({
            points: sketchPolylinePx(intPts, themeCtx.sketchScale * 0.5, themeCtx.sketchLength, 53),
            color: c2,
            dash: [5, 3],
          });
          panel.legendItems.push({ label: "Integral", color: c2, dash: [5, 3] });
        }

        // Splitting tree forks & ink multiplet labels above peaks
        const mults = Array.isArray(nmrData.multiplets) ? nmrData.multiplets : [];
        for (const m of mults) {
          let localPeakY = interp1DLinear(m.shift, xs, ys);
          if (Array.isArray(m.positions)) {
            for (const spPos of m.positions) {
              localPeakY = Math.max(localPeakY, interp1DLinear(spPos, xs, ys));
            }
          }
          const baseTreeY = Math.max(localPeakY, 0.28 * yMax) + 0.06 * yMax;
          const nStages = Array.isArray(m.stages) ? m.stages.length : 0;
          if (nStages > 0 && Array.isArray(m.treeForks) && m.treeForks.length > 0) {
            const stageH = (0.17 * yMax) / nStages;
            for (const fk of m.treeForks) {
              const yTop = baseTreeY + (nStages - fk.stage) * stageH;
              const yMid = yTop - 0.35 * stageH;
              const yBot = yTop - 0.92 * stageH;
              panel.overlays.push({
                points: [panel.mapper.toPx(fk.parent, yTop), panel.mapper.toPx(fk.parent, yMid)],
                color: themeCtx.ink,
              });
              const cMin = Math.min(...fk.children);
              const cMax = Math.max(...fk.children);
              panel.overlays.push({
                points: [panel.mapper.toPx(cMin, yMid), panel.mapper.toPx(cMax, yMid)],
                color: themeCtx.ink,
              });
              for (const chP of fk.children) {
                panel.overlays.push({
                  points: [panel.mapper.toPx(chP, yMid), panel.mapper.toPx(chP, yBot)],
                  color: themeCtx.ink,
                });
              }
            }
          }
          const lblText =
            m.label ||
            `${Number(m.shift).toFixed(2)} ppm (${m.multiplicity}, ${m.integral}H)`;
          const lblBaseY = nStages > 0 ? baseTreeY + 0.19 * yMax : baseTreeY + 0.04 * yMax;
          panel.rawAnnotations.push({
            anchorPx: panel.mapper.toPx(m.shift, lblBaseY),
            dxPx: 0,
            dyPx: -10,
            text: lblText,
          });
        }

        const curvePts = xs.map((xv, i) => panel.mapper.toPx(xv, ys[i]));
        panel.primaries.push({
          points: sketchPolylinePx(curvePts, themeCtx.sketchScale, themeCtx.sketchLength, 29),
          color: c0,
        });
        summaryMetricText = `${mults.length} multiplets at ${nmrData.freq_mhz || 400} MHz`;
        panels.push(panel);
      } else if (kind === "xps") {
        const beRaw = d.binding_energy || d.bindingEnergy || d.x || [282, 292];
        const cntRaw = d.counts || d.intensity || d.y || [1000, 1000];
        const showShirley =
          params.show_shirley != null
            ? Boolean(params.show_shirley)
            : d.show_shirley !== false;
        const showComponents =
          params.show_components != null
            ? Boolean(params.show_components)
            : d.show_components !== false;
        const compInput = showComponents
          ? d.component_specs || params.components
          : undefined;
        const sh =
          Array.isArray(d.background) && d.background.length === beRaw.length
            ? d
            : computeShirleyBackgroundJS(beRaw, cntRaw, {
                components: compInput,
                fwhm: params.fwhm || 1.2,
              });
        const order = Array.from({ length: beRaw.length }, (_, i) => i).sort(
          (a, b) => Number(beRaw[a]) - Number(beRaw[b])
        );
        const beAsc = order.map((i) => Number(beRaw[i]));
        const yAsc = order.map((i) => Number(cntRaw[i]));
        const bgAsc = order.map((i) => Number(sh.background[i]));
        const envAsc = Array.isArray(sh.envelope)
          ? order.map((i) => Number(sh.envelope[i]))
          : yAsc;
        const comps = showComponents && Array.isArray(sh.components) ? sh.components : [];

        const [yLo, yHi] = arrayMinMax([...yAsc, ...envAsc, ...bgAsc], 0.0, 1000.0);
        const ySpan = Math.max(yHi - yLo, 1.0);
        const wantRes =
          params.show_residuals != null
            ? Boolean(params.show_residuals)
            : d.show_residuals !== false;
        const showRes = wantRes && comps.length > 0;
        const yTopLim = showRes ? yHi + 0.34 * ySpan : yHi + 0.22 * ySpan;
        const panel = createEmptyPanelSpec(
          "xps",
          box,
          [beAsc[0], beAsc[beAsc.length - 1]],
          [yLo - 0.06 * ySpan, yTopLim],
          forceInvertX,
          false
        );
        panel.xLabel = String(d.x_label || "Binding Energy (eV)");
        panel.yLabel = String(d.y_label || "Intensity (counts)");

        // Shirley background dashed guide
        if (showShirley) {
          const bgPts = beAsc.map((e, i) => panel.mapper.toPx(e, bgAsc[i]));
          panel.overlays.push({
            points: bgPts,
            color: themeCtx.guide,
            dash: [5, 4],
          });
          panel.legendItems.push({ label: "Shirley BG", color: themeCtx.guide, dash: [5, 4] });
        }

        // Component Voigt fills & overlay curves
        comps.forEach((comp, idx) => {
          const col = themeCtx.seriesColors[(idx + 1) % themeCtx.seriesColors.length];
          const compTop = order.map(
            (origI, ascI) =>
              bgAsc[ascI] + Number(comp.y ? comp.y[origI] : 0.0)
          );
          const fillPts = buildPolyFillPx(panel.mapper, beAsc, bgAsc, compTop);
          if (fillPts) panel.fills.push({ points: fillPts, color: col, alpha: 0.22 });
          const cPts = beAsc.map((e, i) => panel.mapper.toPx(e, compTop[i]));
          panel.overlays.push({
            points: sketchPolylinePx(cPts, themeCtx.sketchScale * 0.7, themeCtx.sketchLength, 61 + idx),
            color: col,
          });
          if (comp.label) {
            const yAtC = interp1DLinear(comp.center, beAsc, envAsc);
            panel.rawAnnotations.push({
              anchorPx: panel.mapper.toPx(comp.center, yAtC),
              dxPx: 0,
              dyPx: -14,
              text: comp.label,
              drawLeader: true,
            });
          }
        });

        // Residual strip at top
        if (showRes) {
          const rBase = yHi + 0.18 * ySpan;
          panel.guides.push({
            p0: panel.mapper.toPx(beAsc[0], rBase),
            p1: panel.mapper.toPx(beAsc[beAsc.length - 1], rBase),
            color: themeCtx.guide,
            dash: [2, 3],
          });
          const resPts = beAsc.map((e, i) =>
            panel.mapper.toPx(e, rBase + (yAsc[i] - envAsc[i]))
          );
          panel.overlays.push({ points: resPts, color: c1 });
        }

        // Raw data subsampled markers & total envelope primary curve
        if (comps.length > 0) {
          const stride = Math.max(1, Math.floor(beAsc.length / 55));
          for (let i = 0; i < beAsc.length; i += stride) {
            panel.markers.push({
              pt: panel.mapper.toPx(beAsc[i], yAsc[i]),
              r: 2.8,
              fill: themeCtx.bg,
              stroke: themeCtx.ink,
              shape: "circle",
            });
          }
          const envPts = beAsc.map((e, i) => panel.mapper.toPx(e, envAsc[i]));
          panel.primaries.push({
            points: sketchPolylinePx(envPts, themeCtx.sketchScale, themeCtx.sketchLength, 71),
            color: c0,
          });
          panel.legendItems.push({ label: "Envelope", color: c0 });
        } else {
          const rawPts = beAsc.map((e, i) => panel.mapper.toPx(e, yAsc[i]));
          panel.primaries.push({
            points: sketchPolylinePx(rawPts, themeCtx.sketchScale, themeCtx.sketchLength, 71),
            color: c0,
          });
        }
        summaryMetricText = `Shirley background converged with ${comps.length} Voigt components`;
        panels.push(panel);
      } else if (kind === "bands" || kind === "phonons") {
        const isPh = kind === "phonons";
        const xs = (isPh ? d.q_distances : d.k_distances || [0, 1]).map(Number);
        const shiftFermi = !isPh && params.shift_fermi !== false;
        const ef = !isPh ? Number(d.fermi_energy || 0.0) : 0.0;
        let branches2D;
        if (isPh) {
          const unitKey = String(params.unit || d.unit || "THz").toLowerCase();
          const scale =
            unitKey === "cm-1" || unitKey === "cm^-1"
              ? CODATA2022.thz_to_cm_inv
              : unitKey === "mev"
              ? CODATA2022.thz_to_mev
              : 1.0;
          branches2D = [d.frequencies.map((row) => row.map((v) => Number(v) * scale))];
        } else {
          branches2D = Array.isArray(d.eigenvalues[0][0]) ? d.eigenvalues : [d.eigenvalues];
        }
        let loY = Infinity;
        let hiY = -Infinity;
        for (const spinBlk of branches2D) {
          for (const row of spinBlk) {
            for (const v of row) {
              const sv = Number(v) - (shiftFermi ? ef : 0.0);
              if (sv < loY) loY = sv;
              if (sv > hiY) hiY = sv;
            }
          }
        }
        const yLim = Array.isArray(params.ylim)
          ? params.ylim
          : isPh
          ? [Math.min(0.0, loY - 0.5), hiY * 1.1]
          : [-6.0, 6.0];
        const panel = createEmptyPanelSpec(
          kind,
          box,
          [xs[0], xs[xs.length - 1]],
          yLim,
          false,
          false
        );
        panel.xLabel = "Wavevector Path";
        panel.yLabel = isPh
          ? `Frequency (${params.unit || d.unit || "THz"})`
          : shiftFermi
          ? "E \u2212 E_F (eV)"
          : "Energy (eV)";

        panel.guides.push({
          p0: panel.mapper.toPx(xs[0], 0.0),
          p1: panel.mapper.toPx(xs[xs.length - 1], 0.0),
          color: themeCtx.guide,
          dash: [5, 4],
        });

        const ticks = isPh ? d.q_ticks : d.k_ticks;
        const tLabels = isPh ? d.q_labels : d.k_labels;
        if (Array.isArray(ticks) && Array.isArray(tLabels) && ticks.length === tLabels.length && ticks.length > 0) {
          panel.customXTicks = { ticks, labels: tLabels };
          for (const tk of ticks) {
            panel.guides.push({
              p0: panel.mapper.toPx(tk, yLim[0]),
              p1: panel.mapper.toPx(tk, yLim[1]),
              color: themeCtx.ink,
              alpha: 0.35,
              dash: [],
            });
          }
        }

        branches2D.forEach((spinBlk, sIdx) => {
          const nModes = spinBlk[0] ? spinBlk[0].length : 0;
          for (let m = 0; m < nModes; m += 1) {
            let hasImag = false;
            const pts = xs.map((xv, i) => {
              const yv = Number(spinBlk[i][m]) - (shiftFermi ? ef : 0.0);
              if (isPh && yv < -0.03) hasImag = true;
              return panel.mapper.toPx(xv, yv);
            });
            panel.primaries.push({
              points: sketchPolylinePx(pts, themeCtx.sketchScale, themeCtx.sketchLength, 101 + m * 5 + sIdx),
              color: hasImag ? c1 : sIdx === 0 ? c0 : c1,
            });
          }
        });
        summaryMetricText = isPh
          ? `${branches2D[0][0].length} phonon branches`
          : `${branches2D[0][0].length} electronic bands`;
        panels.push(panel);
      } else if (kind === "dos" || kind === "cohp") {
        if (kind === "dos") {
          const shiftFermi = params.shift_fermi !== false;
          const ef = Number(d.fermi_energy || 0.0);
          const es = d.energies.map((e) => Number(e) - (shiftFermi ? ef : 0.0));
          const up = d.total_dos.map(Number);
          const dn = Array.isArray(d.spin_down_dos) ? d.spin_down_dos.map((v) => -Math.abs(Number(v))) : null;
          const [eMin, eMax] = Array.isArray(params.xlim) ? params.xlim : arrayMinMax(es, -8.0, 8.0);
          const [, upHi] = arrayMinMax(up, 0.0, 1.0);
          const [dnLo] = dn ? arrayMinMax(dn, -1.0, 0.0) : [0.0, 0.0];
          const panel = createEmptyPanelSpec(
            "dos",
            box,
            [eMin, eMax],
            [dn ? dnLo * 1.15 : 0.0, upHi * 1.16],
            false,
            false
          );
          panel.xLabel = shiftFermi ? "E \u2212 E_F (eV)" : "Energy (eV)";
          panel.yLabel = "DOS (states/eV)";
          const eRef = shiftFermi ? 0.0 : ef;
          panel.guides.push({
            p0: panel.mapper.toPx(eRef, panel.mapper.yLim[0]),
            p1: panel.mapper.toPx(eRef, panel.mapper.yLim[1]),
            color: themeCtx.guide,
            dash: [5, 4],
          });
          const fillUp = buildPolyFillPx(panel.mapper, es, 0.0, up);
          if (fillUp) panel.fills.push({ points: fillUp, color: c2, alpha: 0.25 });
          panel.primaries.push({
            points: sketchPolylinePx(
              es.map((e, i) => panel.mapper.toPx(e, up[i])),
              themeCtx.sketchScale,
              themeCtx.sketchLength,
              43
            ),
            color: c0,
          });
          if (dn) {
            panel.guides.push({
              p0: panel.mapper.toPx(eMin, 0.0),
              p1: panel.mapper.toPx(eMax, 0.0),
              color: themeCtx.ink,
              alpha: 0.45,
              dash: [],
            });
            const fillDn = buildPolyFillPx(panel.mapper, es, 0.0, dn);
            if (fillDn) panel.fills.push({ points: fillDn, color: c1, alpha: 0.25 });
            panel.overlays.push({
              points: sketchPolylinePx(
                es.map((e, i) => panel.mapper.toPx(e, dn[i])),
                themeCtx.sketchScale,
                themeCtx.sketchLength,
                47
              ),
              color: c1,
            });
          }
          summaryMetricText = `Electronic DOS (EF = ${ef.toFixed(2)} eV)`;
          panels.push(panel);
        } else {
          // Vertical -pCOHP(E) matching plot_cohp(orientation="vertical")
          const es = d.energies.map(Number);
          const minus = params.minus_cohp != null ? Boolean(params.minus_cohp) : d.minus_cohp !== false;
          const sign = minus && !d.is_coop ? -1.0 : 1.0;
          const table = params.integrated ? d.icohp : d.cohp;
          const keys = Array.isArray(d.interactions) ? d.interactions : Object.keys(table || {});
          const yLim = Array.isArray(params.ylim) ? params.ylim : [-8.0, 5.5];
          let xLo = -0.5;
          let xHi = 0.5;
          keys.forEach((k) => {
            const arr = table[k] || [];
            arr.forEach((v, idx) => {
              if (es[idx] >= yLim[0] && es[idx] <= yLim[1]) {
                const sv = sign * Number(v);
                if (sv < xLo) xLo = sv;
                if (sv > xHi) xHi = sv;
              }
            });
          });
          const xPad = 0.14 * Math.max(xHi - xLo, 0.5);
          const panel = createEmptyPanelSpec(
            "cohp",
            box,
            [xLo - xPad, xHi + xPad],
            yLim,
            false,
            false
          );
          panel.xLabel = d.is_coop ? "COOP" : minus ? "\u2212pCOHP" : "pCOHP";
          panel.yLabel = "E \u2212 E_F (eV)";

          // Straight zero & E_F guides
          panel.guides.push(
            {
              p0: panel.mapper.toPx(panel.mapper.xLim[0], 0.0),
              p1: panel.mapper.toPx(panel.mapper.xLim[1], 0.0),
              color: themeCtx.guide,
              dash: [5, 4],
            },
            {
              p0: panel.mapper.toPx(0.0, yLim[0]),
              p1: panel.mapper.toPx(0.0, yLim[1]),
              color: themeCtx.ink,
              alpha: 0.45,
              dash: [],
            }
          );

          keys.forEach((k, idx) => {
            const vals = (table[k] || []).map((v) => sign * Number(v));
            const col = themeCtx.seriesColors[idx % themeCtx.seriesColors.length];
            if (idx === 0) {
              const posPts = [];
              const negPts = [];
              for (let i = 0; i < es.length; i += 1) {
                posPts.push(panel.mapper.toPx(Math.max(0.0, vals[i]), es[i]));
                negPts.push(panel.mapper.toPx(Math.min(0.0, vals[i]), es[i]));
              }
              for (let i = es.length - 1; i >= 0; i -= 1) {
                posPts.push(panel.mapper.toPx(0.0, es[i]));
                negPts.push(panel.mapper.toPx(0.0, es[i]));
              }
              panel.fills.push(
                { points: posPts, color: c0, alpha: 0.20 },
                { points: negPts, color: c1, alpha: 0.20 }
              );
            }
            const pts = es.map((e, i) => panel.mapper.toPx(vals[i], e));
            const targetList = idx === 0 ? panel.primaries : panel.overlays;
            targetList.push({
              points: sketchPolylinePx(pts, themeCtx.sketchScale, themeCtx.sketchLength, 113 + idx * 7),
              color: col,
              dash: idx === 0 ? [] : [5, 3],
            });
            panel.legendItems.push({ label: k, color: col, dash: idx === 0 ? [] : [5, 3] });
          });
          summaryMetricText = `${keys.length} COHP bonding interactions`;
          panels.push(panel);
        }
      } else if (kind === "cv" || kind === "tafel" || kind === "battery" || kind === "dqdv") {
        if (kind === "cv") {
          const pot = (d.potential || d.x).map(Number);
          const cur = (d.current || d.y).map(Number);
          const invertUs = String(params.convention || "iupac").toLowerCase() === "us";
          const [eLo, eHi] = arrayMinMax(pot, 0.0, 1.0);
          const [jLo, jHi] = arrayMinMax(cur, -1.0, 1.0);
          const eSpan = Math.max(eHi - eLo, 0.1);
          const jSpan = Math.max(jHi - jLo, 0.1);
          const panel = createEmptyPanelSpec(
            "cv",
            box,
            [eLo - 0.06 * eSpan, eHi + 0.06 * eSpan],
            [jLo - 0.22 * jSpan, jHi + 0.26 * jSpan],
            invertUs,
            false
          );
          panel.xLabel = "Potential E (V vs. RHE)";
          panel.yLabel = "Current Density j (mA/cm\u00b2)";

          panel.guides.push({
            p0: panel.mapper.toPx(panel.mapper.xLim[0], 0.0),
            p1: panel.mapper.toPx(panel.mapper.xLim[1], 0.0),
            color: themeCtx.guide,
            dash: [3, 3],
          });

          let idxPa = 0;
          let idxPc = 0;
          for (let i = 1; i < cur.length; i += 1) {
            if (cur[i] > cur[idxPa]) idxPa = i;
            if (cur[i] < cur[idxPc]) idxPc = i;
          }
          const ePa = pot[idxPa];
          const jPa = cur[idxPa];
          const ePc = pot[idxPc];
          const jPc = cur[idxPc];
          const eHalf = 0.5 * (ePa + ePc);
          const depMv = Math.abs(ePa - ePc) * 1000.0;

          panel.guides.push({
            p0: panel.mapper.toPx(eHalf, panel.mapper.yLim[0]),
            p1: panel.mapper.toPx(eHalf, panel.mapper.yLim[1]),
            color: themeCtx.guide,
            dash: [5, 4],
          });

          const cvPts = pot.map((e, i) => panel.mapper.toPx(e, cur[i]));
          panel.primaries.push({
            points: sketchPolylinePx(cvPts, themeCtx.sketchScale, themeCtx.sketchLength, 127),
            color: c0,
          });
          panel.markers.push(
            { pt: panel.mapper.toPx(ePa, jPa), r: 4.0, fill: c0, stroke: themeCtx.ink, shape: "circle" },
            { pt: panel.mapper.toPx(ePc, jPc), r: 4.0, fill: c0, stroke: themeCtx.ink, shape: "circle" }
          );
          panel.rawAnnotations.push(
            {
              anchorPx: panel.mapper.toPx(ePa, jPa),
              dxPx: 0,
              dyPx: -15,
              text: `E_pa (${ePa.toFixed(2)} V)`,
            },
            {
              anchorPx: panel.mapper.toPx(ePc, jPc),
              dxPx: 0,
              dyPx: 16,
              text: `E_pc (${ePc.toFixed(2)} V)`,
            },
            {
              axesFrac: [0.04, 0.94],
              ha: "left",
              va: "top",
              text: `E_1/2 = ${eHalf.toFixed(3)} V\n\u0394E_p = ${depMv.toFixed(0)} mV`,
              boxed: true,
            }
          );
          summaryMetricText = `E1/2 = ${eHalf.toFixed(3)} V, Delta Ep = ${depMv.toFixed(0)} mV`;
          panels.push(panel);
        } else if (kind === "tafel") {
          const eta = d.overpotential.map(Number);
          const logJ = d.current_density.map((j) => Math.log10(Math.max(Math.abs(Number(j)), 1e-12)));
          const n = logJ.length;
          let sx = 0;
          let sy = 0;
          let sxx = 0;
          let sxy = 0;
          for (let i = 0; i < n; i += 1) {
            sx += logJ[i];
            sy += eta[i];
            sxx += logJ[i] * logJ[i];
            sxy += logJ[i] * eta[i];
          }
          const slope = (n * sxy - sx * sy) / Math.max(n * sxx - sx * sx, 1e-12);
          const intercept = (sy - slope * sx) / n;
          const [xLo, xHi] = arrayMinMax(logJ, -2.0, 2.0);
          const [yLo, yHi] = arrayMinMax(eta, 0.0, 150.0);
          const xSpan = Math.max(xHi - xLo, 0.5);
          const ySpan = Math.max(yHi - yLo, 10.0);
          const panel = createEmptyPanelSpec(
            "tafel",
            box,
            [xLo - 0.08 * xSpan, xHi + 0.08 * xSpan],
            [yLo - 0.14 * ySpan, yHi + 0.24 * ySpan],
            false,
            false
          );
          panel.xLabel = "log\u2081\u2080|j| (mA/cm\u00b2)";
          panel.yLabel = `Overpotential \u03b7 (${d.unit || "mV"})`;

          panel.overlays.push({
            points: [
              panel.mapper.toPx(xLo, slope * xLo + intercept),
              panel.mapper.toPx(xHi, slope * xHi + intercept),
            ],
            color: c1,
            dash: [5, 4],
          });
          for (let i = 0; i < n; i += 1) {
            panel.markers.push({
              pt: panel.mapper.toPx(logJ[i], eta[i]),
              r: 4.2,
              fill: c0,
              stroke: themeCtx.ink,
              shape: "circle",
            });
          }
          const bMvDec =
            String(d.unit || "mV").toLowerCase() === "v"
              ? Math.abs(slope) * 1000.0
              : Math.abs(slope);
          panel.rawAnnotations.push({
            axesFrac: [0.05, 0.93],
            ha: "left",
            va: "top",
            text: `Tafel b = ${bMvDec.toFixed(1)} mV/dec`,
            boxed: true,
          });
          summaryMetricText = `Tafel slope b = ${bMvDec.toFixed(1)} mV/dec`;
          panels.push(panel);
        } else if (kind === "battery") {
          const cap = (d.capacity || d.x).map(Number);
          const vDis = (d.voltage || d.y).map(Number);
          const vChg = Array.isArray(d.charge_voltage) ? d.charge_voltage.map(Number) : null;
          const allV = vChg ? [...vDis, ...vChg] : vDis;
          const [qLo, qHi] = arrayMinMax(cap, 0.0, 165.0);
          const [vLo, vHi] = arrayMinMax(allV, 2.5, 4.2);
          const qSpan = Math.max(qHi - qLo, 1.0);
          const vSpan = Math.max(vHi - vLo, 0.2);
          const panel = createEmptyPanelSpec(
            "battery",
            box,
            [Math.min(0.0, qLo) - 0.03 * qSpan, qHi + 0.06 * qSpan],
            [vLo - 0.14 * vSpan, vHi + 0.18 * vSpan],
            false,
            false
          );
          panel.xLabel = `Specific Capacity (${d.capacity_unit || "mAh/g"})`;
          panel.yLabel = "Voltage (V)";

          if (vChg && vChg.length === cap.length) {
            const hystFill = buildPolyFillPx(panel.mapper, cap, vDis, vChg);
            if (hystFill) panel.fills.push({ points: hystFill, color: c4, alpha: 0.16 });
            panel.overlays.push({
              points: sketchPolylinePx(
                cap.map((q, i) => panel.mapper.toPx(q, vChg[i])),
                themeCtx.sketchScale,
                themeCtx.sketchLength,
                139
              ),
              color: c1,
              dash: [6, 4],
            });
            panel.legendItems.push(
              { label: "Discharge", color: c0 },
              { label: "Charge", color: c1, dash: [6, 4] }
            );
          }
          panel.primaries.push({
            points: sketchPolylinePx(
              cap.map((q, i) => panel.mapper.toPx(q, vDis[i])),
              themeCtx.sketchScale,
              themeCtx.sketchLength,
              137
            ),
            color: c0,
          });
          summaryMetricText = `Galvanostatic profile up to ${qHi.toFixed(0)} ${d.capacity_unit || "mAh/g"}`;
          panels.push(panel);
        } else {
          // dQ/dV
          const solved =
            Array.isArray(d.v_grid) && Array.isArray(d.dqdv)
              ? { v: d.v_grid.map(Number), dqdv: d.dqdv.map(Number) }
              : computeDqDvJS(d.voltage, d.capacity, params.smooth_window || 5);
          const [vLo, vHi] = arrayMinMax(solved.v, 2.8, 4.0);
          const [yLo, yHi] = arrayMinMax(solved.dqdv, 0.0, 100.0);
          const vSpan = Math.max(vHi - vLo, 0.1);
          const ySpan = Math.max(yHi - Math.min(0.0, yLo), 1.0);
          const panel = createEmptyPanelSpec(
            "dqdv",
            box,
            [vLo - 0.06 * vSpan, vHi + 0.06 * vSpan],
            [Math.min(0.0, yLo) - 0.08 * ySpan, yHi + 0.22 * ySpan],
            false,
            false
          );
          panel.xLabel = "Voltage (V)";
          panel.yLabel = `dQ/dV (${d.capacity_unit || "mAh/g"}/V)`;
          panel.guides.push({
            p0: panel.mapper.toPx(panel.mapper.xLim[0], 0.0),
            p1: panel.mapper.toPx(panel.mapper.xLim[1], 0.0),
            color: themeCtx.guide,
            dash: [3, 3],
          });
          const fillPts = buildPolyFillPx(panel.mapper, solved.v, 0.0, solved.dqdv);
          if (fillPts) panel.fills.push({ points: fillPts, color: c0, alpha: 0.16 });
          panel.primaries.push({
            points: sketchPolylinePx(
              solved.v.map((vv, i) => panel.mapper.toPx(vv, solved.dqdv[i])),
              themeCtx.sketchScale,
              themeCtx.sketchLength,
              149
            ),
            color: c0,
          });
          let pkIdx = 0;
          for (let i = 1; i < solved.dqdv.length; i += 1) {
            if (Math.abs(solved.dqdv[i]) > Math.abs(solved.dqdv[pkIdx])) pkIdx = i;
          }
          panel.markers.push({
            pt: panel.mapper.toPx(solved.v[pkIdx], solved.dqdv[pkIdx]),
            r: 4.0,
            fill: c0,
            stroke: themeCtx.ink,
            shape: "circle",
          });
          panel.rawAnnotations.push({
            anchorPx: panel.mapper.toPx(solved.v[pkIdx], solved.dqdv[pkIdx]),
            dxPx: 0,
            dyPx: -14,
            text: `${solved.v[pkIdx].toFixed(2)} V`,
          });
          summaryMetricText = `Redox peak at ${solved.v[pkIdx].toFixed(2)} V`;
          panels.push(panel);
        }
      } else if (kind === "eos" || kind === "hull_2d" || kind === "volcano" || kind === "defect_formation") {
        if (kind === "eos") {
          const vs = (d.volumes || d.x).map(Number);
          const es = (d.energies || d.y).map(Number);
          const fit =
            d.fit && d.fit.v0 != null
              ? d.fit
              : vs.length >= 4
              ? fitBirchMurnaghanJS(vs, es, { energyBasis: d.energy_basis || "cell" })
              : null;
          const [vLo, vHi] = arrayMinMax(vs, 8.0, 20.0);
          const [eLo, eHi] = arrayMinMax(es, -5.0, 0.0);
          const vSpan = Math.max(vHi - vLo, 1.0);
          const eSpan = Math.max(eHi - eLo, 1e-3);
          const panel = createEmptyPanelSpec(
            "eos",
            box,
            [vLo - 0.06 * vSpan, vHi + 0.06 * vSpan],
            [eLo - 0.14 * eSpan, eHi + 0.36 * eSpan],
            false,
            false
          );
          const basis = String(d.energy_basis || (fit && fit.energy_basis) || "cell");
          panel.xLabel = basis === "atom" ? "Volume (\u00c5\u00b3/atom)" : "Cell Volume (\u00c5\u00b3)";
          panel.yLabel =
            basis === "atom"
              ? "Energy (eV/atom)"
              : basis === "formula_unit"
              ? "Energy (eV/f.u.)"
              : "Energy (eV/cell)";

          if (fit) {
            const fitPts = fit.v_fit.map((vv, i) => panel.mapper.toPx(vv, fit.e_fit[i]));
            panel.overlays.push({
              points: sketchPolylinePx(fitPts, themeCtx.sketchScale * 0.8, themeCtx.sketchLength, 157),
              color: c0,
            });
            panel.legendItems.push({ label: "Birch\u2013Murnaghan", color: c0 });
            panel.rawAnnotations.push({
              axesFrac: [0.50, 0.88],
              ha: "center",
              va: "top",
              text: `V0 = ${fit.v0.toFixed(2)} \u00c5\u00b3 | B0 = ${fit.b0_gpa.toFixed(1)} GPa\nB0' = ${fit.b0_prime.toFixed(2)} | RMSE = ${
                fit.rmse_ev < 1e-3 ? fit.rmse_ev.toExponential(1) : fit.rmse_ev.toFixed(3)
              } eV`,
              boxed: true,
            });
            summaryMetricText = `V0 = ${fit.v0.toFixed(2)} A^3, B0 = ${fit.b0_gpa.toFixed(1)} GPa, B0' = ${fit.b0_prime.toFixed(2)}`;
          }
          for (let i = 0; i < vs.length; i += 1) {
            panel.markers.push({
              pt: panel.mapper.toPx(vs[i], es[i]),
              r: 4.5,
              fill: c3,
              stroke: themeCtx.ink,
              shape: "circle",
            });
          }
          panels.push(panel);
        } else if (kind === "hull_2d") {
          const xs = (d.compositions || d.x).map(Number);
          const ys = (d.energies || d.y).map(Number);
          const labels = Array.isArray(d.labels) ? d.labels : [];
          const lowerIdx = computeLowerHull2DJS(xs, ys);
          const lowerSet = new Set(lowerIdx);
          const hullX = lowerIdx.map((i) => xs[i]);
          const hullY = lowerIdx.map((i) => ys[i]);
          const [yLo, yHi] = arrayMinMax(ys, -0.5, 0.1);
          const ySpan = Math.max(yHi - yLo, 0.25);
          const panel = createEmptyPanelSpec(
            "hull_2d",
            box,
            [-0.06, 1.06],
            [yLo - 0.32 * ySpan, yHi + 0.36 * ySpan],
            false,
            false
          );
          panel.xLabel = String(d.xlabel || "Mole Fraction x_B");
          panel.yLabel = "Formation Energy (eV/atom)";

          panel.guides.push({
            p0: panel.mapper.toPx(-0.06, 0.0),
            p1: panel.mapper.toPx(1.06, 0.0),
            color: themeCtx.guide,
            dash: [5, 4],
          });

          const hullPts = hullX.map((xv, i) => panel.mapper.toPx(xv, hullY[i]));
          panel.primaries.push({
            points: sketchPolylinePx(hullPts, themeCtx.sketchScale, themeCtx.sketchLength, 163),
            color: c0,
          });

          for (let i = 0; i < xs.length; i += 1) {
            const isStable = lowerSet.has(i);
            if (!isStable) {
              const yHull = interp1DLinear(xs[i], hullX, hullY);
              panel.guides.push({
                p0: panel.mapper.toPx(xs[i], yHull),
                p1: panel.mapper.toPx(xs[i], ys[i]),
                color: c1,
                dash: [2, 3],
              });
            }
            const pt = panel.mapper.toPx(xs[i], ys[i]);
            panel.markers.push({
              pt,
              r: isStable ? 4.8 : 4.4,
              fill: isStable ? c2 : themeCtx.bg,
              stroke: isStable ? themeCtx.ink : c1,
              shape: isStable ? "circle" : "diamond",
            });
            if (labels[i]) {
              panel.rawAnnotations.push({
                anchorPx: pt,
                dxPx: 0,
                dyPx: isStable ? 17 : -15,
                text: String(labels[i]),
                drawLeader: true,
              });
            }
          }
          summaryMetricText = `${lowerIdx.length} stable convex-hull phases`;
          panels.push(panel);
        } else if (kind === "volcano") {
          const xs = d.descriptors.map(Number);
          const ys = d.activities.map(Number);
          const labels = Array.isArray(d.labels) ? d.labels : [];
          const [xLoRaw, xHiRaw] = arrayMinMax(xs, -0.5, 0.5);
          const [yLoRaw, yHiRaw] = arrayMinMax(ys, -5.0, 0.0);
          const xSpan = Math.max(xHiRaw - xLoRaw, 0.4);
          const ySpan = Math.max(yHiRaw - yLoRaw, 0.5);
          const xLo = xLoRaw - 0.12 * xSpan;
          const xHi = xHiRaw + 0.12 * xSpan;
          const panel = createEmptyPanelSpec(
            "volcano",
            box,
            [xLo, xHi],
            [yLoRaw - 0.18 * ySpan, yHiRaw + 0.22 * ySpan],
            false,
            Boolean(params.invert_y)
          );
          panel.xLabel = String(d.xlabel || "Descriptor \u0394G_ads (eV)");
          panel.yLabel = String(d.ylabel || "Activity / log\u2081\u2080(j\u2080)");

          let apexIdx = 0;
          for (let i = 1; i < ys.length; i += 1) {
            if (ys[i] > ys[apexIdx]) apexIdx = i;
          }
          const xApex = xs[apexIdx];
          const bandW = 0.08 * xSpan;
          const bandPts = [
            panel.mapper.toPx(xApex - bandW, panel.mapper.yLim[0]),
            panel.mapper.toPx(xApex + bandW, panel.mapper.yLim[0]),
            panel.mapper.toPx(xApex + bandW, panel.mapper.yLim[1]),
            panel.mapper.toPx(xApex - bandW, panel.mapper.yLim[1]),
          ];
          panel.fills.push({ points: bandPts, color: c4, alpha: 0.15 });

          // Fit strong- and weak-binding linear legs
          const fitLine = (indices) => {
            if (indices.length < 2) return null;
            let sx = 0;
            let sy = 0;
            let sxx = 0;
            let sxy = 0;
            for (const i of indices) {
              sx += xs[i];
              sy += ys[i];
              sxx += xs[i] * xs[i];
              sxy += xs[i] * ys[i];
            }
            const m = indices.length;
            const sl = (m * sxy - sx * sy) / Math.max(m * sxx - sx * sx, 1e-12);
            const ic = (sy - sl * sx) / m;
            return [sl, ic];
          };
          const leftIdx = xs.map((_, i) => i).filter((i) => xs[i] <= xApex + 1e-9);
          const rightIdx = xs.map((_, i) => i).filter((i) => xs[i] >= xApex - 1e-9);
          const lLeg = fitLine(leftIdx);
          const rLeg = fitLine(rightIdx);
          if (lLeg) {
            panel.overlays.push({
              points: sketchPolylinePx(
                [
                  panel.mapper.toPx(xLo, lLeg[0] * xLo + lLeg[1]),
                  panel.mapper.toPx(xApex, lLeg[0] * xApex + lLeg[1]),
                ],
                themeCtx.sketchScale * 0.7,
                themeCtx.sketchLength,
                173
              ),
              color: c0,
            });
          }
          if (rLeg) {
            panel.overlays.push({
              points: sketchPolylinePx(
                [
                  panel.mapper.toPx(xApex, rLeg[0] * xApex + rLeg[1]),
                  panel.mapper.toPx(xHi, rLeg[0] * xHi + rLeg[1]),
                ],
                themeCtx.sketchScale * 0.7,
                themeCtx.sketchLength,
                179
              ),
              color: c1,
            });
          }

          for (let i = 0; i < xs.length; i += 1) {
            const pt = panel.mapper.toPx(xs[i], ys[i]);
            panel.markers.push({
              pt,
              r: 4.5,
              fill: c3,
              stroke: themeCtx.ink,
              shape: "circle",
            });
            if (labels[i]) {
              const isLeft = xs[i] < xApex - 0.01 * xSpan;
              const isRight = xs[i] > xApex + 0.01 * xSpan;
              const dxOut = isLeft ? -16 : isRight ? 16 : 0;
              const dyOut = -16;
              panel.rawAnnotations.push({
                anchorPx: pt,
                dxPx: dxOut,
                dyPx: dyOut,
                text: String(labels[i]),
                preferUpward: true,
              });
            }
          }
          summaryMetricText = `Sabatier optimum near ${labels[apexIdx] || ""} (${xApex.toFixed(2)} eV)`;
          panels.push(panel);
        } else {
          // Defect formation energy E^f(E_F)
          const gap = Number(d.band_gap || params.band_gap || 1.12);
          const eLo = -0.04 * gap;
          const eHi = 1.04 * gap;
          const defectEntries = Object.entries(d.defects || {});
          const solved = defectEntries.map(([name, states]) => ({
            name,
            env: computeDefectEnvelopeJS(states, eLo, eHi),
          }));
          let yLo = Infinity;
          let yHi = -Infinity;
          for (const item of solved) {
            for (const [, yv] of item.env.curve) {
              if (yv < yLo) yLo = yv;
              if (yv > yHi) yHi = yv;
            }
          }
          const ySpan = Math.max(yHi - yLo, 0.5);
          const panel = createEmptyPanelSpec(
            "defect_formation",
            box,
            [eLo, eHi],
            [yLo - 0.10 * ySpan, yHi + 0.20 * ySpan],
            false,
            false
          );
          panel.xLabel = "Fermi Level E_F \u2212 E_VBM (eV)";
          panel.yLabel = "Formation Energy E^f (eV)";

          // VBM = 0 and CBM = Eg straight vertical bounds
          for (const bx of [0.0, gap]) {
            panel.guides.push({
              p0: panel.mapper.toPx(bx, panel.mapper.yLim[0]),
              p1: panel.mapper.toPx(bx, panel.mapper.yLim[1]),
              color: themeCtx.ink,
              alpha: 0.45,
              dash: [3, 3],
            });
          }

          solved.forEach((item, idx) => {
            const col = themeCtx.seriesColors[idx % themeCtx.seriesColors.length];
            const pts = item.env.curve.map(([xv, yv]) => panel.mapper.toPx(xv, yv));
            panel.primaries.push({
              points: sketchPolylinePx(pts, themeCtx.sketchScale * 0.75, themeCtx.sketchLength, 191 + idx),
              color: col,
            });
            panel.legendItems.push({ label: item.name, color: col });
            for (const tr of item.env.transitions) {
              const pt = panel.mapper.toPx(tr.x, tr.y);
              panel.markers.push({
                pt,
                r: 4.0,
                fill: col,
                stroke: themeCtx.ink,
                shape: "circle",
              });
              // Outward upward normal bisector offset (Pillar 3)
              panel.rawAnnotations.push({
                anchorPx: pt,
                dxPx: 0,
                dyPx: -14,
                text: tr.label,
                drawLeader: true,
              });
            }
          });
          summaryMetricText = `${solved.length} defect envelopes across Eg = ${gap.toFixed(2)} eV`;
          panels.push(panel);
        }
      } else if (
        kind === "reaction_profile" ||
        kind === "neb" ||
        kind === "md_timeseries" ||
        kind === "trajectory"
      ) {
        if (kind === "md_timeseries" || kind === "trajectory") {
          const xs = (d.frameIndex || d.x || [0, 1]).map(Number);
          const metricKey = String(params.metric || "deltaEnergyEv");
          const ys = (
            d[metricKey] ||
            (d.hasEnergy ? d.deltaEnergyEv : d.rmsdA) ||
            d.y ||
            [0, 0]
          ).map(Number);
          const [xLo, xHi] = arrayMinMax(xs, 0, Math.max(1, xs.length - 1));
          const [yLo, yHi] = arrayMinMax(ys, 0.0, 1.0);
          const ySpan = Math.max(yHi - yLo, 0.05);
          const panel = createEmptyPanelSpec(
            "traj",
            box,
            [xLo, xHi],
            [yLo - 0.15 * ySpan, yHi + 0.22 * ySpan],
            false,
            false
          );
          panel.xLabel = "Trajectory Frame";
          panel.yLabel =
            metricKey === "rmsdA"
              ? "RMSD (\u00c5)"
              : metricKey === "trackedDistanceA"
              ? d.trackedPairLabel || "Distance (\u00c5)"
              : "\u0394E (eV)";
          const pts = xs.map((xv, i) => panel.mapper.toPx(xv, ys[i]));
          panel.seekPointsPx = pts;
          panel.primaries.push({
            points: sketchPolylinePx(pts, themeCtx.sketchScale, themeCtx.sketchLength, 199),
            color: c0,
          });
          const activeFr = params.activeFrame != null ? Number(params.activeFrame) : -1;
          pts.forEach((pt, idx) => {
            panel.markers.push({
              pt,
              r: idx === activeFr ? 5.8 : 3.6,
              fill: idx === activeFr ? c1 : themeCtx.bg,
              stroke: idx === activeFr ? themeCtx.ink : c0,
              shape: "circle",
            });
          });
          summaryMetricText = `${xs.length} trajectory frames`;
          panels.push(panel);
        } else {
          // Reaction Profile / NEB
          const ys = d.energies.map(Number);
          const xs = Array.isArray(d.reaction_coord)
            ? d.reaction_coord.map(Number)
            : ys.map((_, i) => (ys.length > 1 ? i / (ys.length - 1) : 0.0));
          const unit = String(d.unit || params.unit || "eV");
          const [xLo, xHi] = arrayMinMax(xs, 0.0, 1.0);
          const [yLo, yHi] = arrayMinMax(ys, -0.2, 1.0);
          const ySpan = Math.max(yHi - yLo, 0.35);
          const panel = createEmptyPanelSpec(
            "neb",
            box,
            [xLo - 0.04 * Math.max(xHi - xLo, 1.0), xHi + 0.04 * Math.max(xHi - xLo, 1.0)],
            [yLo - 0.16 * ySpan, yHi + 0.28 * ySpan],
            false,
            false
          );
          panel.xLabel = "Normalized Reaction Coordinate \u03be";
          panel.yLabel = `Relative Energy (${unit})`;

          panel.guides.push({
            p0: panel.mapper.toPx(panel.mapper.xLim[0], 0.0),
            p1: panel.mapper.toPx(panel.mapper.xLim[1], 0.0),
            color: themeCtx.guide,
            dash: [5, 4],
          });

          // Smooth cubic Hermite spline through NEB images
          const densePts = [];
          for (let i = 0; i < xs.length - 1; i += 1) {
            for (let s = 0; s < 16; s += 1) {
              const t = s / 16;
              const h = 3 * t * t - 2 * t * t * t;
              const xv = xs[i] + (xs[i + 1] - xs[i]) * t;
              const yv = ys[i] + (ys[i + 1] - ys[i]) * h;
              densePts.push(panel.mapper.toPx(xv, yv));
            }
          }
          densePts.push(panel.mapper.toPx(xs[xs.length - 1], ys[ys.length - 1]));
          panel.primaries.push({
            points: sketchPolylinePx(densePts, themeCtx.sketchScale, themeCtx.sketchLength, 211),
            color: c1,
          });

          let tsIdx = 0;
          for (let i = 1; i < ys.length; i += 1) {
            if (ys[i] > ys[tsIdx]) tsIdx = i;
          }
          const imagePts = xs.map((xv, i) => panel.mapper.toPx(xv, ys[i]));
          panel.seekPointsPx = imagePts;
          imagePts.forEach((pt, i) => {
            panel.markers.push({
              pt,
              r: i === tsIdx ? 5.0 : 4.0,
              fill: i === tsIdx ? c1 : themeCtx.bg,
              stroke: i === tsIdx ? themeCtx.ink : c1,
              shape: "circle",
            });
          });

          const eaVal = ys[tsIdx] - ys[0];
          panel.rawAnnotations.push({
            anchorPx: imagePts[tsIdx],
            dxPx: 0,
            dyPx: -18,
            text: `TS (Ea = ${eaVal >= 0 ? "+" : ""}${eaVal.toFixed(2)} ${unit})`,
            drawLeader: true,
          });
          summaryMetricText = `TS activation barrier Ea = ${eaVal.toFixed(2)} ${unit}`;
          panels.push(panel);
        }
      } else {
        // MLIP Parity & Uncertainty (y = x)
        const yt = (d.y_true || d.x || [0, 1]).map(Number);
        const yp = (d.y_pred || d.y || [0, 1]).map(Number);
        const yStd = Array.isArray(d.y_std || d.y_err) ? (d.y_std || d.y_err).map(Number) : null;
        const unit = String(d.unit || params.unit || "eV");
        const [loAll, hiAll] = arrayMinMax([...yt, ...yp], -1.0, 1.0);
        const span = Math.max(hiAll - loAll, 0.5);
        const lim = [loAll - 0.10 * span, hiAll + 0.10 * span];
        const panel = createEmptyPanelSpec("parity", box, lim, lim, false, false);
        panel.xLabel = `Reference (${unit})`;
        panel.yLabel = `Predicted (${unit})`;

        // Straight y = x guide
        panel.guides.push({
          p0: panel.mapper.toPx(lim[0], lim[0]),
          p1: panel.mapper.toPx(lim[1], lim[1]),
          color: themeCtx.ink,
          alpha: 0.62,
          dash: [5, 4],
        });

        // Pillar 5: Uncertainty error bars behind scatter markers
        if (yStd && params.show_uncertainty !== false) {
          for (let i = 0; i < yt.length; i += 1) {
            const sVal = Math.abs(yStd[i] || 0.0);
            if (sVal <= 0) continue;
            const pBot = panel.mapper.toPx(yt[i], yp[i] - sVal);
            const pTop = panel.mapper.toPx(yt[i], yp[i] + sVal);
            panel.sticks.push(
              { p0: pBot, p1: pTop, color: c0, alpha: 0.55 },
              { p0: [pBot[0] - 3, pBot[1]], p1: [pBot[0] + 3, pBot[1]], color: c0, alpha: 0.55 },
              { p0: [pTop[0] - 3, pTop[1]], p1: [pTop[0] + 3, pTop[1]], color: c0, alpha: 0.55 }
            );
          }
        }

        let mae = 0.0;
        let mse = 0.0;
        let meanT = 0.0;
        for (let i = 0; i < yt.length; i += 1) {
          const err = yp[i] - yt[i];
          mae += Math.abs(err);
          mse += err * err;
          meanT += yt[i];
          panel.markers.push({
            pt: panel.mapper.toPx(yt[i], yp[i]),
            r: 4.2,
            fill: c0,
            stroke: themeCtx.ink,
            shape: "circle",
          });
        }
        const n = Math.max(yt.length, 1);
        mae /= n;
        const rmse = Math.sqrt(mse / n);
        meanT /= n;
        let ssTot = 0.0;
        for (let i = 0; i < yt.length; i += 1) {
          const dT = yt[i] - meanT;
          ssTot += dT * dT;
        }
        const r2 = ssTot > 1e-12 ? 1.0 - mse / ssTot : 1.0;

        if (params.show_metrics !== false) {
          panel.rawAnnotations.push({
            axesFrac: [0.04, 0.94],
            ha: "left",
            va: "top",
            text: `MAE = ${mae.toFixed(3)} ${unit}\nRMSE = ${rmse.toFixed(3)} ${unit}\nR\u00b2 = ${r2.toFixed(3)}`,
            boxed: true,
          });
        }
        summaryMetricText = `MAE = ${mae.toFixed(3)} ${unit}, RMSE = ${rmse.toFixed(3)} ${unit}, R^2 = ${r2.toFixed(3)}`;
        panels.push(panel);
      }
    }

    // Apply custom axis-label overrides when explicitly provided in opts
    if (panels.length > 0) {
      if (opts.xLabel) panels[0].xLabel = String(opts.xLabel);
      if (opts.yLabel) panels[0].yLabel = String(opts.yLabel);
    }

    // Finalize ticks, optional straight gridlines, and anti-collided ink annotations
    for (const p of panels) {
      p.xTicks =
        p.customXTicks ||
        computeNiceTicksJS(p.mapper.xLim[0], p.mapper.xLim[1], Math.max(3, Math.floor(p.box.w / 95)));
      p.yTicks = computeNiceTicksJS(
        p.mapper.yLim[0],
        p.mapper.yLim[1],
        Math.max(3, Math.floor(p.box.h / 65))
      );
      if (themeCtx.grid) {
        for (const xv of p.xTicks.ticks) {
          p.guides.unshift({
            p0: p.mapper.toPx(xv, p.mapper.yLim[0]),
            p1: p.mapper.toPx(xv, p.mapper.yLim[1]),
            color: themeCtx.guide,
            alpha: themeCtx.gridAlpha,
            dash: [4, 4],
          });
        }
        for (const yv of p.yTicks.ticks) {
          p.guides.unshift({
            p0: p.mapper.toPx(p.mapper.xLim[0], yv),
            p1: p.mapper.toPx(p.mapper.xLim[1], yv),
            color: themeCtx.guide,
            alpha: themeCtx.gridAlpha,
            dash: [4, 4],
          });
        }
      }
      p.annotations = resolvePanelAnnotationsPx(p.rawAnnotations, p.box, themeCtx.fontSize);
    }

    const titleText = scene.title || "";
    const ariaSummary = [
      titleText || `${kind.toUpperCase()} 2D scientific plot`,
      panels.map((p) => `${p.xLabel} vs ${p.yLabel || "shared energy"}`).join("; "),
      summaryMetricText,
      themeCtx.precise ? "precise zero-wiggle mode" : `preset ${themeCtx.presetName}`,
    ]
      .filter(Boolean)
      .join(" — ");

    const pxToData = (px, py) => {
      let chosen = panels[0];
      let chosenIdx = 0;
      for (let i = 0; i < panels.length; i += 1) {
        const b = panels[i].box;
        if (px >= b.x && px <= b.x + b.w) {
          chosen = panels[i];
          chosenIdx = i;
          break;
        }
      }
      const [dx, dy] = chosen.mapper.toData(px, py);
      return { x: dx, y: dy, panelIndex: chosenIdx };
    };

    const dataToPx = (dx, dy, panelIndex) => {
      const p = panels[clamp(Number(panelIndex || 0), 0, panels.length - 1)];
      return p.mapper.toPx(dx, dy);
    };

    const nearestFrameAtPx = (px, py) => {
      const p = panels[0];
      if (p.seekPointsPx && p.seekPointsPx.length > 0) {
        let bestIdx = 0;
        let bestD = Infinity;
        for (let i = 0; i < p.seekPointsPx.length; i += 1) {
          const dX = Math.abs(px - p.seekPointsPx[i][0]);
          if (dX < bestD) {
            bestD = dX;
            bestIdx = i;
          }
        }
        return bestIdx;
      }
      const [dx] = p.mapper.toData(px, py);
      return Math.max(0, Math.round(dx));
    };

    return {
      width,
      height,
      kind,
      plotType: scene.plot_type,
      title: titleText,
      theme: themeCtx,
      preset: themeCtx.presetName,
      precise: themeCtx.precise,
      inkColor: themeCtx.ink,
      bgColor: themeCtx.bg,
      strokeWeights: themeCtx.sw,
      ariaSummary,
      panels,
      pxToData,
      dataToPx,
      nearestFrameAtPx,
    };
  }

  function drawRoundedRectCanvas(ctx, x, y, w, h, r) {
    const rad = Math.min(r, 0.5 * w, 0.5 * h);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }

  function renderPlot2DCanvasJS(canvasOrCtx, datasetOrScene, optsInput) {
    if (!canvasOrCtx) {
      throw new Error("renderPlot2DCanvasJS requires a <canvas> element or 2D context.");
    }
    const opts = Object.assign({}, optsInput || {});
    let ctx;
    let width = Number(opts.width || 0);
    let height = Number(opts.height || 0);

    if (typeof canvasOrCtx.getContext === "function") {
      const canvas = canvasOrCtx;
      const dpr =
        opts.dpr != null
          ? Number(opts.dpr)
          : typeof window !== "undefined" && window.devicePixelRatio
          ? Math.min(2.0, Number(window.devicePixelRatio))
          : 1.0;
      const cssW =
        width > 0
          ? width
          : canvas.clientWidth > 0
          ? canvas.clientWidth
          : canvas.width > 0
          ? canvas.width
          : 680;
      const cssH =
        height > 0
          ? height
          : canvas.clientHeight > 0
          ? canvas.clientHeight
          : canvas.height > 0
          ? canvas.height
          : 440;
      width = Math.round(cssW);
      height = Math.round(cssH);
      if (opts.autoResize !== false) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }
      ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Unable to acquire 2D context from canvas.");
      if (typeof ctx.setTransform === "function") {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    } else {
      ctx = canvasOrCtx;
      if (width <= 0) width = (ctx.canvas && ctx.canvas.width) || 680;
      if (height <= 0) height = (ctx.canvas && ctx.canvas.height) || 440;
    }

    const layout = layoutPlot2DSceneJS(
      datasetOrScene,
      Object.assign({}, opts, { width, height })
    );
    const tc = layout.theme;
    const sw = tc.sw;
    const fontCss = (px) => `${Math.round(px * 10) / 10}px '${tc.fontFamily}', 'Comic Neue', sans-serif`;

    if (canvasOrCtx && typeof canvasOrCtx.setAttribute === "function") {
      canvasOrCtx.setAttribute("aria-label", layout.ariaSummary);
    }

    // 1. Figure background
    ctx.save();
    ctx.fillStyle = tc.figBg;
    ctx.fillRect(0, 0, width, height);

    if (layout.title) {
      ctx.fillStyle = tc.ink;
      ctx.font = fontCss(tc.titleSize);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(layout.title, width * 0.5, Math.max(16, layout.panels[0].box.y * 0.48));
    }

    for (const p of layout.panels) {
      const b = p.box;
      ctx.fillStyle = tc.bg;
      ctx.fillRect(b.x, b.y, b.w, b.h);

      // Clip interior data artists to panel box
      ctx.save();
      ctx.beginPath();
      ctx.rect(b.x, b.y, b.w, b.h);
      ctx.clip();

      // 2. Shaded fills
      for (const fl of p.fills) {
        if (!fl.points || fl.points.length < 3) continue;
        ctx.save();
        ctx.globalAlpha = fl.alpha != null ? fl.alpha : 0.20;
        ctx.fillStyle = fl.color;
        ctx.beginPath();
        ctx.moveTo(fl.points[0][0], fl.points[0][1]);
        for (let i = 1; i < fl.points.length; i += 1) {
          ctx.lineTo(fl.points[i][0], fl.points[i][1]);
        }
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      // 3. Straight reference guides (Pillar 4)
      for (const gd of p.guides) {
        ctx.save();
        ctx.strokeStyle = gd.color || tc.guide;
        ctx.lineWidth = sw.guide;
        ctx.globalAlpha = gd.alpha != null ? gd.alpha : 0.80;
        if (typeof ctx.setLineDash === "function") ctx.setLineDash(gd.dash || []);
        ctx.beginPath();
        ctx.moveTo(gd.p0[0], gd.p0[1]);
        ctx.lineTo(gd.p1[0], gd.p1[1]);
        ctx.stroke();
        ctx.restore();
      }

      // 4. Spectral sticks & uncertainty bars strictly behind primary curves (Pillar 5)
      for (const st of p.sticks) {
        ctx.save();
        ctx.strokeStyle = st.color;
        ctx.lineWidth = sw.overlay;
        ctx.globalAlpha = st.alpha != null ? st.alpha : 0.72;
        ctx.beginPath();
        ctx.moveTo(st.p0[0], st.p0[1]);
        ctx.lineTo(st.p1[0], st.p1[1]);
        ctx.stroke();
        ctx.restore();
      }

      // 5. Subordinate overlays (sw.overlay)
      for (const ov of p.overlays) {
        if (!ov.points || ov.points.length < 2) continue;
        ctx.save();
        ctx.strokeStyle = ov.color;
        ctx.lineWidth = sw.overlay;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        if (typeof ctx.setLineDash === "function") ctx.setLineDash(ov.dash || []);
        ctx.beginPath();
        ctx.moveTo(ov.points[0][0], ov.points[0][1]);
        for (let i = 1; i < ov.points.length; i += 1) {
          ctx.lineTo(ov.points[i][0], ov.points[i][1]);
        }
        ctx.stroke();
        ctx.restore();
      }

      // 6. Primary data curves (sw.primary)
      for (const pr of p.primaries) {
        if (!pr.points || pr.points.length < 2) continue;
        ctx.save();
        ctx.strokeStyle = pr.color;
        ctx.lineWidth = sw.primary;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        if (typeof ctx.setLineDash === "function") ctx.setLineDash(pr.dash || []);
        ctx.beginPath();
        ctx.moveTo(pr.points[0][0], pr.points[0][1]);
        for (let i = 1; i < pr.points.length; i += 1) {
          ctx.lineTo(pr.points[i][0], pr.points[i][1]);
        }
        ctx.stroke();
        ctx.restore();
      }

      // 7. Scatter markers
      for (const mk of p.markers) {
        ctx.save();
        ctx.fillStyle = mk.fill;
        ctx.strokeStyle = mk.stroke;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        if (mk.shape === "diamond") {
          const r = mk.r * 1.2;
          ctx.moveTo(mk.pt[0], mk.pt[1] - r);
          ctx.lineTo(mk.pt[0] + r, mk.pt[1]);
          ctx.lineTo(mk.pt[0], mk.pt[1] + r);
          ctx.lineTo(mk.pt[0] - r, mk.pt[1]);
          ctx.closePath();
        } else {
          ctx.arc(mk.pt[0], mk.pt[1], mk.r, 0, 2.0 * Math.PI);
        }
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      ctx.restore(); // end clip

      // 8. Straight L-spines (sw.frame), ticks, and ink axis labels (Pillar 1, 2, 4)
      ctx.save();
      ctx.strokeStyle = tc.ink;
      ctx.lineWidth = sw.frame;
      ctx.lineCap = "square";
      ctx.beginPath();
      ctx.moveTo(b.x, b.y);
      ctx.lineTo(b.x, b.y + b.h);
      ctx.lineTo(b.x + b.w, b.y + b.h);
      ctx.stroke();

      ctx.lineWidth = Math.max(1.0, sw.guide);
      ctx.fillStyle = tc.ink;
      ctx.font = fontCss(tc.fontSize * 0.88);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (let i = 0; i < p.xTicks.ticks.length; i += 1) {
        const [tx] = p.mapper.toPx(p.xTicks.ticks[i], p.mapper.yLim[0]);
        if (tx < b.x - 1 || tx > b.x + b.w + 1) continue;
        ctx.beginPath();
        ctx.moveTo(tx, b.y + b.h);
        ctx.lineTo(tx, b.y + b.h + 5);
        ctx.stroke();
        ctx.fillText(String(p.xTicks.labels[i]), tx, b.y + b.h + 7);
      }

      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i < p.yTicks.ticks.length; i += 1) {
        const [, ty] = p.mapper.toPx(p.mapper.xLim[0], p.yTicks.ticks[i]);
        if (ty < b.y - 1 || ty > b.y + b.h + 1) continue;
        ctx.beginPath();
        ctx.moveTo(b.x - 5, ty);
        ctx.lineTo(b.x, ty);
        ctx.stroke();
        if (!p.hideYLabels) {
          ctx.fillText(String(p.yTicks.labels[i]), b.x - 8, ty);
        }
      }

      ctx.font = fontCss(tc.fontSize);
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      if (p.xLabel) {
        ctx.fillText(p.xLabel, b.x + b.w * 0.5, height - 6);
      }
      if (p.yLabel && !p.hideYLabels) {
        ctx.save();
        ctx.translate(15, b.y + b.h * 0.5);
        ctx.rotate(-0.5 * Math.PI);
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(p.yLabel, 0, 0);
        ctx.restore();
      }
      ctx.restore();

      // 9. Outward-normal leaders (sw.leader), un-sketched paper halos, and ink annotations
      for (const ann of p.annotations) {
        if (ann.leader) {
          ctx.save();
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = sw.leader;
          ctx.beginPath();
          ctx.moveTo(ann.leader[0][0], ann.leader[0][1]);
          ctx.lineTo(ann.leader[1][0], ann.leader[1][1]);
          ctx.stroke();
          ctx.restore();
        }
        if (ann.boxed) {
          ctx.save();
          ctx.globalAlpha = 0.90;
          ctx.fillStyle = tc.bg;
          drawRoundedRectCanvas(ctx, ann.x, ann.y, ann.w, ann.h, 5);
          ctx.fill();
          ctx.globalAlpha = 0.85;
          ctx.strokeStyle = tc.guide;
          ctx.lineWidth = 1.05;
          ctx.stroke();
          ctx.restore();
        }

        ctx.save();
        ctx.fillStyle = tc.ink;
        ctx.font = fontCss(ann.fontSize);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const startY = ann.cy - 0.5 * (ann.lines.length - 1) * ann.lineHeight;
        for (let l = 0; l < ann.lines.length; l += 1) {
          const ty = startY + l * ann.lineHeight;
          if (!ann.boxed && typeof ctx.strokeText === "function") {
            ctx.save();
            ctx.lineJoin = "round";
            ctx.lineWidth = 3.6;
            ctx.strokeStyle = tc.bg;
            ctx.globalAlpha = 0.88;
            ctx.strokeText(ann.lines[l], ann.cx, ty);
            ctx.restore();
          }
          ctx.fillText(ann.lines[l], ann.cx, ty);
        }
        ctx.restore();
      }

      // 10. Un-sketched legend box with ink labels
      if (p.legendItems.length > 0 && opts.showLegend !== false) {
        const legFs = tc.fontSize * 0.82;
        const rowH = legFs * 1.35;
        let maxLblW = 0;
        for (const item of p.legendItems) {
          maxLblW = Math.max(maxLblW, estimateTextWidthPx(item.label, legFs));
        }
        const legW = maxLblW + 34;
        const legH = p.legendItems.length * rowH + 10;
        const lx = b.x + b.w - legW - 8;
        const ly = b.y + 8;
        ctx.save();
        ctx.globalAlpha = 0.90;
        ctx.fillStyle = tc.bg;
        ctx.strokeStyle = tc.ink;
        ctx.lineWidth = 1.0;
        drawRoundedRectCanvas(ctx, lx, ly, legW, legH, 5);
        ctx.fill();
        ctx.stroke();
        ctx.restore();

        p.legendItems.forEach((item, idx) => {
          const ry = ly + 5 + (idx + 0.5) * rowH;
          ctx.save();
          ctx.strokeStyle = item.color;
          ctx.lineWidth = sw.primary;
          if (typeof ctx.setLineDash === "function") ctx.setLineDash(item.dash || []);
          ctx.beginPath();
          ctx.moveTo(lx + 7, ry);
          ctx.lineTo(lx + 23, ry);
          ctx.stroke();
          ctx.restore();

          ctx.save();
          ctx.fillStyle = tc.ink;
          ctx.font = fontCss(legFs);
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(item.label, lx + 28, ry);
          ctx.restore();
        });
      }
    }

    ctx.restore();
    return layout;
  }

  function renderTrajectorySparklineCanvasJS(canvasOrCtx, metricsOrFrames, optsInput) {
    const opts = Object.assign({ height: 120, metric: "deltaEnergyEv" }, optsInput || {});
    const metrics =
      metricsOrFrames && Array.isArray(metricsOrFrames.frameIndex)
        ? metricsOrFrames
        : computeTrajectoryMetricsJS(metricsOrFrames, opts);
    const chosenMetric =
      opts.metric === "deltaEnergyEv" && !metrics.hasEnergy
        ? "rmsdA"
        : opts.metric || "deltaEnergyEv";
    return renderPlot2DCanvasJS(
      canvasOrCtx,
      {
        kind: "md_timeseries",
        title: opts.title || "",
        params: { metric: chosenMetric, activeFrame: opts.activeFrame },
        data: metrics,
      },
      opts
    );
  }

  let _cachedNodePlotFontCss = null;
  function _loadNodePlotPatrickHandFontCss() {
    /* @xm-standalone-start:return ""; */
    if (_cachedNodePlotFontCss !== null) return _cachedNodePlotFontCss;
    if (typeof require === "function" && typeof __dirname === "string") {
      try {
        const fs = require("fs");
        const path = require("path");
        const fp = path.join(__dirname, "..", "fonts", "PatrickHand-Regular.ttf");
        if (fs.existsSync(fp)) {
          const b64 = fs.readFileSync(fp).toString("base64");
          _cachedNodePlotFontCss =
            "@font-face { font-family: 'Patrick Hand'; font-style: normal;" +
            " font-weight: 400; src: url('data:font/ttf;base64," +
            b64 +
            "') format('truetype'); }";
          return _cachedNodePlotFontCss;
        }
      } catch (_err) {
        _cachedNodePlotFontCss = "";
      }
    }
    _cachedNodePlotFontCss = "";
    return "";
    /* @xm-standalone-end */
  }

  function pointsToSvgPathD(pts, closed) {
    if (!pts || !pts.length) return "";
    const parts = [`M ${fmtSvg(pts[0][0])} ${fmtSvg(pts[0][1])}`];
    for (let i = 1; i < pts.length; i += 1) {
      parts.push(`L ${fmtSvg(pts[i][0])} ${fmtSvg(pts[i][1])}`);
    }
    if (closed) parts.push("Z");
    return parts.join(" ");
  }

  function exportPlot2DSVGJS(datasetOrScene, optsInput) {
    const opts = Object.assign({ width: 680, height: 440 }, optsInput || {});
    const layout = layoutPlot2DSceneJS(datasetOrScene, opts);
    const tc = layout.theme;
    const sw = tc.sw;
    const W = layout.width;
    const H = layout.height;
    const fontAttr = escapeXml(`'${tc.fontFamily}', 'Comic Neue', 'DejaVu Sans', sans-serif`);

    const fontCssBlocks = [];
    if (opts.fontCss) {
      fontCssBlocks.push(String(opts.fontCss));
    } else if (root && root.XM_FONT_CSS) {
      fontCssBlocks.push(String(root.XM_FONT_CSS));
    } else if (
      typeof document !== "undefined" &&
      typeof document.querySelectorAll === "function"
    ) {
      for (const stEl of Array.from(document.querySelectorAll("style"))) {
        const matches = String(stEl.textContent || "").match(
          /@font-face\s*\{[^}]*\}/g
        );
        if (matches) fontCssBlocks.push(...matches);
      }
    }
    if (!fontCssBlocks.length) {
      const nodeFont = _loadNodePlotPatrickHandFontCss();
      if (nodeFont) fontCssBlocks.push(nodeFont);
    }

    const styleCss = [
      ...fontCssBlocks,
      `svg { font-family: '${tc.fontFamily}', 'Comic Neue', sans-serif; }`,
    ].join("\n");

    const clipDefs = layout.panels
      .map(
        (p, idx) =>
          `    <clipPath id="xm-plot2d-clip-${idx}"><rect x="${fmtSvg(
            p.box.x
          )}" y="${fmtSvg(p.box.y)}" width="${fmtSvg(p.box.w)}" height="${fmtSvg(
            p.box.h
          )}"/></clipPath>`
      )
      .join("\n");

    const els = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeXml(
        layout.ariaSummary
      )}" data-kind="${escapeXml(layout.kind)}" data-preset="${escapeXml(
        tc.presetName
      )}" data-precise="${tc.precise ? "true" : "false"}">`,
      `  <defs>`,
      `    <style type="text/css"><![CDATA[\n${styleCss}\n    ]]></style>`,
      clipDefs,
      `  </defs>`,
    ];

    if (!opts.transparent) {
      els.push(
        `  <rect class="xm-figure-bg" width="${W}" height="${H}" fill="${escapeXml(
          tc.figBg
        )}"/>`
      );
    }

    if (layout.title) {
      els.push(
        `  <text class="xm-plot-title" x="${fmtSvg(W * 0.5)}" y="${fmtSvg(
          Math.max(16, layout.panels[0].box.y * 0.48)
        )}" fill="${escapeXml(tc.ink)}" font-family="${fontAttr}" font-size="${fmtSvg(
          tc.titleSize
        )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
          layout.title
        )}</text>`
      );
    }

    layout.panels.forEach((p, pIdx) => {
      const b = p.box;
      els.push(`  <g class="xm-panel" data-panel="${escapeXml(p.id)}">`);
      els.push(
        `    <rect class="xm-axes-bg" x="${fmtSvg(b.x)}" y="${fmtSvg(
          b.y
        )}" width="${fmtSvg(b.w)}" height="${fmtSvg(b.h)}" fill="${escapeXml(
          tc.bg
        )}"/>`
      );
      els.push(`    <g clip-path="url(#xm-plot2d-clip-${pIdx})">`);

      // Shaded fills
      for (const fl of p.fills) {
        const dStr = pointsToSvgPathD(fl.points, true);
        if (!dStr) continue;
        els.push(
          `      <path class="xm-fill" d="${dStr}" fill="${escapeXml(
            fl.color
          )}" fill-opacity="${fmtSvg(fl.alpha != null ? fl.alpha : 0.20)}" stroke="none"/>`
        );
      }

      // Straight reference guides
      for (const gd of p.guides) {
        const dashAttr =
          gd.dash && gd.dash.length
            ? ` stroke-dasharray="${gd.dash.join(" ")}"`
            : "";
        els.push(
          `      <line class="xm-tier-guide" data-tier="guide" x1="${fmtSvg(
            gd.p0[0]
          )}" y1="${fmtSvg(gd.p0[1])}" x2="${fmtSvg(gd.p1[0])}" y2="${fmtSvg(
            gd.p1[1]
          )}" stroke="${escapeXml(gd.color || tc.guide)}" stroke-width="${fmtSvg(
            sw.guide
          )}" stroke-opacity="${fmtSvg(
            gd.alpha != null ? gd.alpha : 0.80
          )}"${dashAttr}/>`
        );
      }

      // Spectral sticks & uncertainty bars behind primary curves (Pillar 5)
      for (const st of p.sticks) {
        els.push(
          `      <line class="xm-tier-stick" data-tier="overlay" x1="${fmtSvg(
            st.p0[0]
          )}" y1="${fmtSvg(st.p0[1])}" x2="${fmtSvg(st.p1[0])}" y2="${fmtSvg(
            st.p1[1]
          )}" stroke="${escapeXml(st.color)}" stroke-width="${fmtSvg(
            sw.overlay
          )}" stroke-opacity="${fmtSvg(st.alpha != null ? st.alpha : 0.72)}"/>`
        );
      }

      // Subordinate overlays
      for (const ov of p.overlays) {
        const dStr = pointsToSvgPathD(ov.points, false);
        if (!dStr) continue;
        const dashAttr =
          ov.dash && ov.dash.length
            ? ` stroke-dasharray="${ov.dash.join(" ")}"`
            : "";
        els.push(
          `      <path class="xm-tier-overlay" data-tier="overlay" d="${dStr}" fill="none" stroke="${escapeXml(
            ov.color
          )}" stroke-width="${fmtSvg(
            sw.overlay
          )}" stroke-linecap="round" stroke-linejoin="round"${dashAttr}/>`
        );
      }

      // Primary data curves
      for (const pr of p.primaries) {
        const dStr = pointsToSvgPathD(pr.points, false);
        if (!dStr) continue;
        const dashAttr =
          pr.dash && pr.dash.length
            ? ` stroke-dasharray="${pr.dash.join(" ")}"`
            : "";
        els.push(
          `      <path class="xm-tier-primary" data-tier="primary" d="${dStr}" fill="none" stroke="${escapeXml(
            pr.color
          )}" stroke-width="${fmtSvg(
            sw.primary
          )}" stroke-linecap="round" stroke-linejoin="round"${dashAttr}/>`
        );
      }

      // Scatter markers
      for (const mk of p.markers) {
        if (mk.shape === "diamond") {
          const r = mk.r * 1.2;
          const dStr = `M ${fmtSvg(mk.pt[0])} ${fmtSvg(mk.pt[1] - r)} L ${fmtSvg(
            mk.pt[0] + r
          )} ${fmtSvg(mk.pt[1])} L ${fmtSvg(mk.pt[0])} ${fmtSvg(
            mk.pt[1] + r
          )} L ${fmtSvg(mk.pt[0] - r)} ${fmtSvg(mk.pt[1])} Z`;
          els.push(
            `      <path class="xm-marker" d="${dStr}" fill="${escapeXml(
              mk.fill
            )}" stroke="${escapeXml(mk.stroke)}" stroke-width="1.25"/>`
          );
        } else {
          els.push(
            `      <circle class="xm-marker" cx="${fmtSvg(mk.pt[0])}" cy="${fmtSvg(
              mk.pt[1]
            )}" r="${fmtSvg(mk.r)}" fill="${escapeXml(mk.fill)}" stroke="${escapeXml(
              mk.stroke
            )}" stroke-width="1.25"/>`
          );
        }
      }

      els.push(`    </g>`);

      // Straight L-spines (sw.frame), ticks, and ink axis labels
      els.push(
        `    <path class="xm-tier-frame" data-tier="frame" d="M ${fmtSvg(
          b.x
        )} ${fmtSvg(b.y)} L ${fmtSvg(b.x)} ${fmtSvg(b.y + b.h)} L ${fmtSvg(
          b.x + b.w
        )} ${fmtSvg(b.y + b.h)}" fill="none" stroke="${escapeXml(
          tc.ink
        )}" stroke-width="${fmtSvg(sw.frame)}" stroke-linecap="square"/>`
      );

      const tickLw = Math.max(1.0, sw.guide);
      const tickFs = tc.fontSize * 0.88;
      for (let i = 0; i < p.xTicks.ticks.length; i += 1) {
        const [tx] = p.mapper.toPx(p.xTicks.ticks[i], p.mapper.yLim[0]);
        if (tx < b.x - 1 || tx > b.x + b.w + 1) continue;
        els.push(
          `    <line class="xm-tick" x1="${fmtSvg(tx)}" y1="${fmtSvg(
            b.y + b.h
          )}" x2="${fmtSvg(tx)}" y2="${fmtSvg(
            b.y + b.h + 5
          )}" stroke="${escapeXml(tc.ink)}" stroke-width="${fmtSvg(tickLw)}"/>`,
          `    <text class="xm-tick-label" x="${fmtSvg(tx)}" y="${fmtSvg(
            b.y + b.h + 15
          )}" fill="${escapeXml(tc.ink)}" font-family="${fontAttr}" font-size="${fmtSvg(
            tickFs
          )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
            p.xTicks.labels[i]
          )}</text>`
        );
      }
      for (let i = 0; i < p.yTicks.ticks.length; i += 1) {
        const [, ty] = p.mapper.toPx(p.mapper.xLim[0], p.yTicks.ticks[i]);
        if (ty < b.y - 1 || ty > b.y + b.h + 1) continue;
        els.push(
          `    <line class="xm-tick" x1="${fmtSvg(b.x - 5)}" y1="${fmtSvg(
            ty
          )}" x2="${fmtSvg(b.x)}" y2="${fmtSvg(ty)}" stroke="${escapeXml(
            tc.ink
          )}" stroke-width="${fmtSvg(tickLw)}"/>`
        );
        if (!p.hideYLabels) {
          els.push(
            `    <text class="xm-tick-label" x="${fmtSvg(b.x - 8)}" y="${fmtSvg(
              ty
            )}" fill="${escapeXml(
              tc.ink
            )}" font-family="${fontAttr}" font-size="${fmtSvg(
              tickFs
            )}" text-anchor="end" dominant-baseline="central">${escapeXml(
              p.yTicks.labels[i]
            )}</text>`
          );
        }
      }

      if (p.xLabel) {
        els.push(
          `    <text class="xm-axis-label" x="${fmtSvg(
            b.x + b.w * 0.5
          )}" y="${fmtSvg(H - 10)}" fill="${escapeXml(
            tc.ink
          )}" font-family="${fontAttr}" font-size="${fmtSvg(
            tc.fontSize
          )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
            p.xLabel
          )}</text>`
        );
      }
      if (p.yLabel && !p.hideYLabels) {
        const yMid = b.y + b.h * 0.5;
        els.push(
          `    <text class="xm-axis-label" x="16" y="${fmtSvg(
            yMid
          )}" transform="rotate(-90 16 ${fmtSvg(yMid)})" fill="${escapeXml(
            tc.ink
          )}" font-family="${fontAttr}" font-size="${fmtSvg(
            tc.fontSize
          )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
            p.yLabel
          )}</text>`
        );
      }

      // Outward-normal leaders, un-sketched paper halos, and ink annotations
      for (const ann of p.annotations) {
        if (ann.leader) {
          els.push(
            `    <line class="xm-tier-leader" data-tier="leader" x1="${fmtSvg(
              ann.leader[0][0]
            )}" y1="${fmtSvg(ann.leader[0][1])}" x2="${fmtSvg(
              ann.leader[1][0]
            )}" y2="${fmtSvg(ann.leader[1][1])}" stroke="${escapeXml(
              tc.ink
            )}" stroke-width="${fmtSvg(sw.leader)}" stroke-linecap="round"/>`
          );
        }
        if (ann.boxed) {
          els.push(
            `    <rect class="xm-halo" x="${fmtSvg(ann.x)}" y="${fmtSvg(
              ann.y
            )}" width="${fmtSvg(ann.w)}" height="${fmtSvg(
              ann.h
            )}" rx="5" ry="5" fill="${escapeXml(
              tc.bg
            )}" fill-opacity="0.90" stroke="${escapeXml(
              tc.guide
            )}" stroke-width="1.05"/>`
          );
        }
        const haloStrokeAttr = ann.boxed
          ? ""
          : ` stroke="${escapeXml(
              tc.bg
            )}" stroke-width="3.6" stroke-linejoin="round" stroke-opacity="0.88" paint-order="stroke"`;
        const startY = ann.cy - 0.5 * (ann.lines.length - 1) * ann.lineHeight;
        for (let l = 0; l < ann.lines.length; l += 1) {
          els.push(
            `    <text class="xm-annotation-text${
              ann.boxed ? "" : " xm-halo"
            }" x="${fmtSvg(ann.cx)}" y="${fmtSvg(
              startY + l * ann.lineHeight
            )}" fill="${escapeXml(
              tc.ink
            )}" font-family="${fontAttr}" font-size="${fmtSvg(
              ann.fontSize
            )}" text-anchor="middle" dominant-baseline="central"${haloStrokeAttr}>${escapeXml(
              ann.lines[l]
            )}</text>`
          );
        }
      }

      // Un-sketched legend box with ink text
      if (p.legendItems.length > 0 && opts.showLegend !== false) {
        const legFs = tc.fontSize * 0.82;
        const rowH = legFs * 1.35;
        let maxLblW = 0;
        for (const item of p.legendItems) {
          maxLblW = Math.max(maxLblW, estimateTextWidthPx(item.label, legFs));
        }
        const legW = maxLblW + 34;
        const legH = p.legendItems.length * rowH + 10;
        const lx = b.x + b.w - legW - 8;
        const ly = b.y + 8;
        els.push(
          `    <rect class="xm-legend-box" x="${fmtSvg(lx)}" y="${fmtSvg(
            ly
          )}" width="${fmtSvg(legW)}" height="${fmtSvg(
            legH
          )}" rx="5" ry="5" fill="${escapeXml(
            tc.bg
          )}" fill-opacity="0.90" stroke="${escapeXml(tc.ink)}" stroke-width="1.0"/>`
        );
        p.legendItems.forEach((item, idx) => {
          const ry = ly + 5 + (idx + 0.5) * rowH;
          const dashAttr =
            item.dash && item.dash.length
              ? ` stroke-dasharray="${item.dash.join(" ")}"`
              : "";
          els.push(
            `    <line x1="${fmtSvg(lx + 7)}" y1="${fmtSvg(ry)}" x2="${fmtSvg(
              lx + 23
            )}" y2="${fmtSvg(ry)}" stroke="${escapeXml(
              item.color
            )}" stroke-width="${fmtSvg(sw.primary)}"${dashAttr}/>`,
            `    <text class="xm-legend-text" x="${fmtSvg(lx + 28)}" y="${fmtSvg(
              ry
            )}" fill="${escapeXml(tc.ink)}" font-family="${fontAttr}" font-size="${fmtSvg(
              legFs
            )}" text-anchor="start" dominant-baseline="central">${escapeXml(
              item.label
            )}</text>`
          );
        });
      }

      els.push(`  </g>`);
    });

    els.push("</svg>");
    return els.join("\n");
  }

  // ---------------------------------------------------------------------------
  // 5. .xkcdmc.json v1.0 Serializer / Validator & <= 80-Col Python Codegen
  // ---------------------------------------------------------------------------

  const SUPPORTED_DATASET_KINDS = Object.freeze([
    "xrd",
    "spectrum",
    "nmr",
    "xps",
    "bands",
    "dos",
    "bands_dos",
    "cohp",
    "phonons",
    "cv",
    "tafel",
    "battery",
    "dqdv",
    "hull_2d",
    "ternary",
    "eos",
    "volcano",
    "defect_formation",
    "reaction_profile",
    "neb",
    "md_timeseries",
    "trajectory",
    "rdf",
    "parity",
  ]);

  const SUPPORTED_SCENE_KINDS = Object.freeze([
    "structure_3d",
    "structure_2d",
    "plot_2d",
    "trajectory",
  ]);

  function deepCloneJSON(val) {
    if (val === undefined) return null;
    return JSON.parse(JSON.stringify(val));
  }

  function validateSchemaVersionJS(verInput) {
    const ver = String(verInput == null ? "" : verInput).trim();
    if (!ver) {
      throw new Error('ParseError: Missing required "schema_version" in .xkcdmc.json.');
    }
    const parts = ver.split(".");
    const major = parseInt(parts[0], 10);
    if (!Number.isFinite(major) || major < 1 || major >= 2) {
      throw new Error(
        `ParseError: Unsupported .xkcdmc.json schema_version "${ver}" (supported major version: 1.x).`
      );
    }
    return ver;
  }

  function normalizeStructureEntryForProjectJS(entry) {
    if (!entry || typeof entry !== "object") {
      throw new Error("ParseError: Project structure entry must be an object.");
    }
    if (typeof entry.toDict === "function") {
      return deepCloneJSON(entry.toDict());
    }
    if (typeof entry.to_dict === "function") {
      return deepCloneJSON(entry.to_dict());
    }
    if (entry.pristine_atoms && Array.isArray(entry.operations)) {
      return {
        schema_version: String(entry.schema_version || "1.0"),
        pristine_atoms: deepCloneJSON(entry.pristine_atoms),
        current_atoms: deepCloneJSON(entry.current_atoms || entry.pristine_atoms),
        operations: deepCloneJSON(entry.operations),
        redo_operations: deepCloneJSON(entry.redo_operations || []),
      };
    }
    if (Array.isArray(entry.symbols) && Array.isArray(entry.positions)) {
      const atomDict = {
        symbols: entry.symbols.map(cleanElementSymbolJS),
        positions: entry.positions.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]),
        cell: Array.isArray(entry.cell)
          ? entry.cell.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])])
          : null,
        pbc: Array.isArray(entry.pbc)
          ? [Boolean(entry.pbc[0]), Boolean(entry.pbc[1]), Boolean(entry.pbc[2])]
          : [Boolean(entry.cell), Boolean(entry.cell), Boolean(entry.cell)],
        site_ids: Array.isArray(entry.site_ids)
          ? entry.site_ids.map(Number)
          : entry.symbols.map((_, i) => i),
        occupancies: Array.isArray(entry.occupancies) ? entry.occupancies.map(Number) : null,
        site_species: Array.isArray(entry.site_species) ? deepCloneJSON(entry.site_species) : null,
        selective_dynamics: Array.isArray(entry.selective_dynamics)
          ? deepCloneJSON(entry.selective_dynamics)
          : null,
        charges: Array.isArray(entry.charges) ? entry.charges.map(Number) : null,
        magnetic_moments:
          entry.magnetic_moments != null ? deepCloneJSON(entry.magnetic_moments) : null,
        energies: entry.energies && typeof entry.energies === "object" ? deepCloneJSON(entry.energies) : {},
        metadata: entry.metadata && typeof entry.metadata === "object" ? deepCloneJSON(entry.metadata) : {},
      };
      return {
        schema_version: "1.0",
        pristine_atoms: atomDict,
        current_atoms: deepCloneJSON(atomDict),
        operations: [],
        redo_operations: [],
      };
    }
    throw new Error(
      "ParseError: Project structure must be a StructureSession dict or AtomsData dict."
    );
  }

  function normalizeDatasetKindJS(rawKind) {
    const k = String(rawKind || "spectrum").trim().toLowerCase();
    const aliasMap = {
      ir: "spectrum",
      raman: "spectrum",
      uvvis: "spectrum",
      xvg: "spectrum",
    };
    const resolved = aliasMap[k] || k;
    if (!SUPPORTED_DATASET_KINDS.includes(resolved)) {
      throw new Error(`ParseError: Unsupported 2D dataset kind "${rawKind}".`);
    }
    return resolved;
  }

  function buildProjectObjectJS(inputRaw) {
    const inp = inputRaw || {};
    const metaIn = inp.metadata || {};
    const themeIn = inp.theme || {};
    const presetObj = getThemePresetJS(themeIn.preset || inp.preset || "classic");
    const fontFamily = String(
      themeIn.font_family || themeIn.fontFamily || presetObj.font || "Patrick Hand"
    );
    const isNonCommercialFont = fontFamily.toLowerCase().includes("xkcd");

    const metadata = {
      title: String(metaIn.title || inp.title || "xkcd-matchem Studio Project"),
      created_utc: String(metaIn.created_utc || new Date().toISOString()),
      xkcd_matchem_version: "0.1.0",
      commercial_safe:
        metaIn.commercial_safe != null
          ? Boolean(metaIn.commercial_safe) && !isNonCommercialFont
          : !isNonCommercialFont,
      description: String(metaIn.description || inp.description || ""),
      provenance:
        metaIn.provenance && typeof metaIn.provenance === "object"
          ? deepCloneJSON(metaIn.provenance)
          : { generator: "xkcd-matchem Browser Studio" },
    };

    const theme = {
      preset: presetObj.name,
      font_family: fontFamily,
      precise_mode: Boolean(
        themeIn.precise_mode != null ? themeIn.precise_mode : inp.precise
      ),
      palette: String(themeIn.palette || "okabe_ito"),
      element_palette: String(themeIn.element_palette || "xkcd"),
      background: String(themeIn.background || presetObj.figure_facecolor),
    };

    const structures = {};
    if (inp.structures && typeof inp.structures === "object") {
      for (const [sid, sVal] of Object.entries(inp.structures)) {
        if (sVal != null) {
          structures[String(sid)] = normalizeStructureEntryForProjectJS(sVal);
        }
      }
    }

    const datasets = {};
    if (inp.datasets && typeof inp.datasets === "object") {
      for (const [did, dVal] of Object.entries(inp.datasets)) {
        if (!dVal || typeof dVal !== "object") continue;
        const kind = normalizeDatasetKindJS(dVal.kind);
        datasets[String(did)] = {
          kind,
          name: String(dVal.name || dVal.title || did),
          units:
            dVal.units && typeof dVal.units === "object"
              ? deepCloneJSON(dVal.units)
              : {},
          provenance: String(dVal.provenance || ""),
          data: deepCloneJSON(dVal.data || {}),
        };
      }
    }

    const scenes = [];
    if (Array.isArray(inp.scenes)) {
      inp.scenes.forEach((sc, idx) => {
        if (!sc || typeof sc !== "object") return;
        const sKind = String(sc.kind || "plot_2d").trim().toLowerCase();
        if (!SUPPORTED_SCENE_KINDS.includes(sKind)) {
          throw new Error(`ParseError: Unsupported scene kind "${sc.kind}".`);
        }
        scenes.push({
          scene_id: String(sc.scene_id || `scene_${idx + 1}`),
          kind: sKind,
          title: String(sc.title || ""),
          source_id: String(sc.source_id || ""),
          plot_type: String(
            sc.plot_type ||
              (sKind === "structure_3d"
                ? "plot_crystal"
                : sKind === "structure_2d"
                ? "plot_molecule"
                : sKind === "trajectory"
                ? "animate_trajectory"
                : "plot_spectrum")
          ),
          params:
            sc.params && typeof sc.params === "object"
              ? deepCloneJSON(sc.params)
              : {},
          preserve_physical_scale:
            sc.preserve_physical_scale != null
              ? Boolean(sc.preserve_physical_scale)
              : true,
        });
      });
    }

    const rasterImports = [];
    if (Array.isArray(inp.raster_imports)) {
      inp.raster_imports.forEach((ri, idx) => {
        if (!ri || typeof ri !== "object") return;
        rasterImports.push({
          asset_id: String(ri.asset_id || `raster_${idx + 1}`),
          name: String(ri.name || `image_${idx + 1}.png`),
          mime_type: String(ri.mime_type || "image/png"),
          width_px: Math.max(1, Math.round(Number(ri.width_px || 256))),
          height_px: Math.max(1, Math.round(Number(ri.height_px || 256))),
          locked_aspect: true,
          data_uri_or_path: String(ri.data_uri_or_path || ""),
        });
      });
    }

    const compIn = inp.composition || {};
    const composition = {
      template: String(compIn.template || "single"),
      width_mm: Number(compIn.width_mm != null ? compIn.width_mm : 180.0),
      height_mm: Number(compIn.height_mm != null ? compIn.height_mm : 120.0),
      panels: Array.isArray(compIn.panels) ? deepCloneJSON(compIn.panels) : [],
      characters: Array.isArray(compIn.characters) ? deepCloneJSON(compIn.characters) : [],
      annotations: Array.isArray(compIn.annotations) ? deepCloneJSON(compIn.annotations) : [],
    };

    const guiOnlyTransforms = [];
    if (Array.isArray(inp.gui_only_transforms)) {
      for (const gt of inp.gui_only_transforms) {
        if (!gt || typeof gt !== "object") continue;
        guiOnlyTransforms.push({
          target_id: String(gt.target_id || ""),
          operation: String(gt.operation || "viewport_override"),
          reason: String(
            gt.reason ||
              "Visual-only GUI transformation lacks a 1:1 quantitative Python plotting API parameter."
          ),
          params:
            gt.params && typeof gt.params === "object"
              ? deepCloneJSON(gt.params)
              : {},
        });
      }
    }

    return {
      schema_version: PROJECT_SCHEMA_VERSION,
      metadata,
      theme,
      structures,
      datasets,
      scenes,
      raster_imports: rasterImports,
      composition,
      gui_only_transforms: guiOnlyTransforms,
    };
  }

  function parseProjectObjectJS(jsonOrObj) {
    let raw = jsonOrObj;
    if (typeof jsonOrObj === "string") {
      try {
        raw = JSON.parse(jsonOrObj);
      } catch (err) {
        throw new Error(`ParseError: Invalid .xkcdmc.json syntax: ${err.message}`);
      }
    }
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new Error("ParseError: .xkcdmc.json root must be a JSON object.");
    }
    const ver = validateSchemaVersionJS(raw.schema_version);
    const built = buildProjectObjectJS(raw);
    built.schema_version = ver;
    return built;
  }

  // PEP-8 (<= 80-col) Python Code Generator for 2D Plots & Full Projects
  function pyQuote(str) {
    return (
      '"' +
      String(str == null ? "" : str)
        .replace(/\\/g, "\\\\")
        .replace(/"/g, '\\"')
        .replace(/\r/g, "")
        .replace(/\n/g, "\\n") +
      '"'
    );
  }

  function fmtPyFloat(val, maxDec) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "0.0";
    if (Object.is(n, -0) || n === 0) return "0.0";
    const dec = maxDec == null ? 5 : maxDec;
    const absN = Math.abs(n);
    if (absN >= 1e5 || absN < 1e-4) {
      return n.toExponential(4);
    }
    let s = n.toFixed(dec).replace(/(\.\d*?[1-9])0+$/, "$1").replace(/\.0+$/, ".0");
    if (!s.includes(".") && !s.includes("e")) s += ".0";
    return s;
  }

  function wrapPyCommentLines(prefix, message, indent) {
    const maxW = MAX_PY_COL - indent.length - 2;
    const full = `${prefix}${message}`;
    const words = full.split(/\s+/).filter(Boolean);
    const lines = [];
    let cur = "";
    for (const w of words) {
      const cand = cur ? `${cur} ${w}` : w;
      if (cand.length <= maxW || !cur) {
        cur = cand;
      } else {
        lines.push(`${indent}# ${cur}`);
        cur = w;
      }
    }
    if (cur) lines.push(`${indent}# ${cur}`);
    return lines;
  }

  function formatPyStringAssignOrKw(indent, lhsOrKw, rawVal, isKw) {
    const sep = isKw ? "=" : " = ";
    const trail = isKw ? "," : "";
    const single = `${indent}${lhsOrKw}${sep}${pyQuote(rawVal)}${trail}`;
    if (single.length <= MAX_PY_COL) return [single];
    const inner = indent + "    ";
    const chunkMax = Math.max(16, MAX_PY_COL - inner.length - 4);
    const restStr = String(rawVal || "").replace(/\r/g, "");
    const chunks = [];
    let rest = restStr;
    while (rest.length > 0) {
      if (rest.length <= chunkMax) {
        chunks.push(rest);
        break;
      }
      let cut = rest.lastIndexOf(" ", chunkMax);
      if (cut < Math.floor(chunkMax * 0.35)) cut = chunkMax;
      else cut += 1;
      chunks.push(rest.slice(0, cut));
      rest = rest.slice(cut);
    }
    const out = [`${indent}${lhsOrKw}${sep}(`];
    for (const ch of chunks) out.push(`${inner}${pyQuote(ch)}`);
    out.push(`${indent})${trail}`);
    return out;
  }

  function formatPyNumberListAssign(indent, varName, arr, maxDec) {
    const tokens = Array.from(arr || [], (v) => fmtPyFloat(v, maxDec));
    const single = `${indent}${varName} = [${tokens.join(", ")}]`;
    if (single.length <= MAX_PY_COL) return [single];
    const inner = indent + "    ";
    const lines = [`${indent}${varName} = [`];
    let cur = "";
    for (let i = 0; i < tokens.length; i += 1) {
      const tok = `${tokens[i]},`;
      const cand = cur ? `${cur} ${tok}` : tok;
      if (inner.length + cand.length <= MAX_PY_COL) {
        cur = cand;
      } else {
        if (cur) lines.push(`${inner}${cur}`);
        cur = tok;
      }
    }
    if (cur) lines.push(`${inner}${cur}`);
    lines.push(`${indent}]`);
    return lines;
  }

  function formatPyStringListAssign(indent, varName, arr) {
    const tokens = Array.from(arr || [], (s) => pyQuote(s));
    const single = `${indent}${varName} = [${tokens.join(", ")}]`;
    if (single.length <= MAX_PY_COL) return [single];
    const inner = indent + "    ";
    const lines = [`${indent}${varName} = [`];
    for (const tok of tokens) {
      if (inner.length + tok.length + 1 <= MAX_PY_COL) {
        lines.push(`${inner}${tok},`);
      } else {
        const raw = JSON.parse(tok);
        const wrapped = formatPyStringAssignOrKw(inner, "", raw, false);
        wrapped[0] = wrapped[0].replace(/\s*=\s*/, "");
        wrapped[wrapped.length - 1] += ",";
        lines.push(...wrapped);
      }
    }
    lines.push(`${indent}]`);
    return lines;
  }

  function formatPy2DMatrixAssign(indent, varName, rows2D, maxDec) {
    const inner = indent + "    ";
    const inner2 = inner + "    ";
    const lines = [`${indent}${varName} = [`];
    for (const row of rows2D) {
      const toks = row.map((v) => fmtPyFloat(v, maxDec));
      const oneRow = `${inner}[${toks.join(", ")}],`;
      if (oneRow.length <= MAX_PY_COL) {
        lines.push(oneRow);
      } else {
        lines.push(`${inner}[`);
        let cur = "";
        for (const t of toks) {
          const item = `${t},`;
          const cand = cur ? `${cur} ${item}` : item;
          if (inner2.length + cand.length <= MAX_PY_COL) {
            cur = cand;
          } else {
            if (cur) lines.push(`${inner2}${cur}`);
            cur = item;
          }
        }
        if (cur) lines.push(`${inner2}${cur}`);
        lines.push(`${inner}],`);
      }
    }
    lines.push(`${indent}]`);
    return lines;
  }

  function subsamplePairForSnippet(xs, ys, maxPts) {
    const cap = maxPts || 240;
    if (xs.length <= cap) return [xs, ys];
    const stride = Math.max(1, Math.ceil(xs.length / cap));
    const xOut = [];
    const yOut = [];
    for (let i = 0; i < xs.length; i += stride) {
      xOut.push(xs[i]);
      yOut.push(ys[i]);
    }
    if (xOut[xOut.length - 1] !== xs[xs.length - 1]) {
      xOut.push(xs[xs.length - 1]);
      yOut.push(ys[ys.length - 1]);
    }
    return [xOut, yOut];
  }

  function emitPlot2DBodyLinesJS(scene, indent, sfx, presetStr) {
    const kind = scene.kind;
    const d = scene.data || {};
    const params = scene.params || {};
    const title = scene.title || "";
    const inner = indent + "    ";
    const lines = [];

    const pushTitleKw = (arr) => {
      if (title) {
        arr.push(...formatPyStringAssignOrKw(inner, "title", title, true));
      }
    };

    if (kind === "xrd" || kind === "spectrum") {
      let rawX = d.x || d.two_theta;
      let rawY = d.y || d.intensity;
      if ((!Array.isArray(rawX) || !Array.isArray(rawY)) && Array.isArray(d.peaks) && d.peaks.length) {
        const bRes = broadenSpectrumJS(d.peaks, {
          fwhm: Number(d.fwhm || params.fwhm || 18.0),
          profile: String(d.profile || params.profile || "lorentzian"),
        });
        rawX = bRes.x;
        rawY = bRes.y;
      }
      const [xs, ys] = subsamplePairForSnippet(rawX || [0, 1], rawY || [0, 1], 240);
      lines.push(...formatPyNumberListAssign(indent, `x${sfx}`, xs, 4));
      lines.push(...formatPyNumberListAssign(indent, `y${sfx}`, ys, 4));
      const pks = Array.isArray(d.peaks) ? d.peaks : [];
      lines.push(`${indent}pks${sfx} = [`);
      for (const pk of pks.slice(0, 18)) {
        const pPos = fmtPyFloat(pk.position != null ? pk.position : pk.two_theta, 4);
        const pInt = fmtPyFloat(pk.intensity, 3);
        const pLbl = pyQuote(pk.label || "");
        const onePk = `${inner}xm.Peak(${pPos}, ${pInt}, ${pLbl}),`;
        if (onePk.length <= MAX_PY_COL) {
          lines.push(onePk);
        } else {
          lines.push(
            `${inner}xm.Peak(`,
            `${inner}    ${pPos},`,
            `${inner}    ${pInt},`,
            ...formatPyStringAssignOrKw(`${inner}    `, "label", pk.label || "", true),
            `${inner}),`
          );
        }
      }
      lines.push(`${indent}]`);
      const specKind = kind === "xrd" ? "xrd" : String(d.modality || "ir");
      lines.push(
        `${indent}spec${sfx} = xm.Spectrum(`,
        `${inner}x=x${sfx},`,
        `${inner}y=y${sfx},`,
        `${inner}kind=${pyQuote(specKind)},`,
        ...formatPyStringAssignOrKw(
          inner,
          "x_label",
          d.x_label || (kind === "xrd" ? "2$\\theta$ (deg)" : "x"),
          true
        ),
        ...formatPyStringAssignOrKw(
          inner,
          "y_label",
          d.y_label || (kind === "xrd" ? "Relative Intensity (%)" : "Intensity"),
          true
        ),
        `${inner}peaks=pks${sfx},`,
        `${indent})`
      );
      if (kind === "xrd") {
        const tt = d.two_theta_range || params.two_theta_range || [10.0, 90.0];
        lines.push(
          `${indent}ax${sfx} = xm.plot_xrd(`,
          `${inner}spec${sfx},`,
          `${inner}two_theta_range=(${fmtPyFloat(tt[0], 2)}, ${fmtPyFloat(tt[1], 2)}),`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      } else {
        const inv =
          params.invert_x != null
            ? Boolean(params.invert_x)
            : Boolean(d.invert_x);
        lines.push(
          `${indent}ax${sfx} = xm.plot_spectrum(`,
          `${inner}spec${sfx},`,
          `${inner}invert_x=${inv ? "True" : "False"},`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      }
    } else if (kind === "nmr") {
      const resList = Array.isArray(d.resonances)
        ? d.resonances
        : Array.isArray(d.multiplets)
        ? d.multiplets
        : Array.isArray(d.shifts_ppm || d.shifts)
        ? (d.shifts_ppm || d.shifts).map((sh, idx) => ({
            shift: Number(sh),
            integral: Array.isArray(d.integrals) ? Number(d.integrals[idx]) : 1.0,
            multiplicity: Array.isArray(d.multiplicities) ? d.multiplicities[idx] : "s",
            j_hz: Array.isArray(d.couplings_hz) ? d.couplings_hz[idx] : 0.0,
            label: Array.isArray(d.labels) ? d.labels[idx] : "",
          }))
        : null;
      if (resList && resList.length > 0) {
        lines.push(`${indent}res${sfx} = [`);
        for (const r of resList) {
          const jVal = Array.isArray(r.j_hz)
            ? `(${r.j_hz.map((v) => fmtPyFloat(v, 2)).join(", ")})`
            : fmtPyFloat(r.j_hz || 0.0, 2);
          lines.push(
            `${inner}{`,
            `${inner}    "shift": ${fmtPyFloat(r.shift, 4)},`,
            `${inner}    "integral": ${fmtPyFloat(r.integral, 2)},`,
            `${inner}    "multiplicity": ${pyQuote(r.multiplicity || "s")},`,
            `${inner}    "j_hz": ${jVal},`,
            ...formatPyStringAssignOrKw(`${inner}    `, '"label"', r.label || "", false).map(
              (ln, li, arr) =>
                li === 0
                  ? ln.replace(' = ', ": ") + (arr.length === 1 ? "," : "")
                  : li === arr.length - 1
                  ? ln + ","
                  : ln
            ),
            `${inner}},`
          );
        }
        lines.push(`${indent}]`);
        const mhz = Number(params.spectrometer_mhz || d.freq_mhz || 400.0);
        lines.push(
          `${indent}ax${sfx} = xm.plot_nmr(`,
          `${inner}res${sfx},`,
          `${inner}spectrometer_mhz=${fmtPyFloat(mhz, 1)},`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      } else {
        const [xs, ys] = subsamplePairForSnippet(d.x || [0, 5], d.y || [0, 1], 260);
        lines.push(...formatPyNumberListAssign(indent, `x${sfx}`, xs, 4));
        lines.push(...formatPyNumberListAssign(indent, `y${sfx}`, ys, 4));
        lines.push(
          `${indent}spec${sfx} = xm.Spectrum(x=x${sfx}, y=y${sfx}, kind="nmr")`,
          `${indent}ax${sfx} = xm.plot_nmr(`,
          `${inner}spec${sfx},`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      }
    } else if (kind === "xps") {
      const beRaw = d.binding_energy || d.bindingEnergy || d.x || [282.0, 292.0];
      const cntRaw = d.counts || d.intensity || d.y || [1000.0, 1000.0];
      const [beS, cntS] = subsamplePairForSnippet(beRaw, cntRaw, 225);
      lines.push(...formatPyNumberListAssign(indent, `be${sfx}`, beS, 3));
      lines.push(...formatPyNumberListAssign(indent, `cnt${sfx}`, cntS, 2));
      const cSpecs = d.component_specs || params.components || [];
      if (Array.isArray(cSpecs) && cSpecs.length > 0) {
        lines.push(`${indent}comps${sfx} = [`);
        for (const c of cSpecs) {
          lines.push(
            `${inner}{`,
            `${inner}    "center": ${fmtPyFloat(c.center != null ? c.center : c.position, 3)},`,
            `${inner}    "amplitude": ${fmtPyFloat(c.amplitude != null ? c.amplitude : 1000.0, 2)},`,
            `${inner}    "fwhm": ${fmtPyFloat(c.fwhm || 1.2, 2)},`,
            `${inner}    "label": ${pyQuote((c.label || "").slice(0, 24))},`,
            `${inner}},`
          );
        }
        lines.push(`${indent}]`);
      }
      lines.push(
        `${indent}ax${sfx} = xm.plot_xps(`,
        `${inner}be${sfx},`,
        `${inner}cnt${sfx},`
      );
      if (Array.isArray(cSpecs) && cSpecs.length > 0) {
        lines.push(`${inner}components=comps${sfx},`);
      }
      lines.push(
        `${inner}background="shirley",`,
        `${inner}show_residuals=${params.show_residuals !== false ? "True" : "False"},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "bands_dos" || kind === "bands" || kind === "dos") {
      if (kind === "bands_dos" || kind === "bands") {
        const kDist = d.k_distances || [0.0, 1.0];
        const eig2d = Array.isArray(d.eigenvalues[0][0]) ? d.eigenvalues[0] : d.eigenvalues;
        lines.push(...formatPyNumberListAssign(indent, `kd${sfx}`, kDist, 4));
        lines.push(...formatPy2DMatrixAssign(indent, `eig${sfx}`, eig2d, 4));
        if (Array.isArray(d.k_ticks) && d.k_ticks.length) {
          lines.push(...formatPyNumberListAssign(indent, `kt${sfx}`, d.k_ticks, 4));
          lines.push(...formatPyStringListAssign(indent, `kl${sfx}`, d.k_labels || []));
        }
        lines.push(
          `${indent}bs${sfx} = xm.BandStructure(`,
          `${inner}k_distances=kd${sfx},`,
          `${inner}eigenvalues=eig${sfx},`,
          `${inner}fermi_energy=${fmtPyFloat(d.fermi_energy || 0.0, 4)},`
        );
        if (Array.isArray(d.k_ticks) && d.k_ticks.length) {
          lines.push(`${inner}k_ticks=kt${sfx},`, `${inner}k_labels=kl${sfx},`);
        }
        lines.push(`${indent})`);
      }
      if (kind === "bands_dos" || kind === "dos") {
        const dosE = d.dos_energies || d.energies || [-5.0, 0.0, 5.0];
        const dosV = d.total_dos || [0.0, 1.0, 0.0];
        const dosEf =
          d.dos_fermi_energy != null ? d.dos_fermi_energy : d.fermi_energy || 0.0;
        lines.push(...formatPyNumberListAssign(indent, `de${sfx}`, dosE, 4));
        lines.push(...formatPyNumberListAssign(indent, `dv${sfx}`, dosV, 4));
        lines.push(
          `${indent}dos${sfx} = xm.DensityOfStates(`,
          `${inner}energies=de${sfx},`,
          `${inner}total_dos=dv${sfx},`,
          `${inner}fermi_energy=${fmtPyFloat(dosEf, 4)},`,
          `${indent})`
        );
      }
      if (kind === "bands_dos") {
        const yl = params.ylim || [-6.0, 6.0];
        lines.push(
          `${indent}fig${sfx}, axes${sfx} = xm.plot_bands_dos(`,
          `${inner}bs${sfx},`,
          `${inner}dos${sfx},`,
          `${inner}ylim=(${fmtPyFloat(yl[0], 2)}, ${fmtPyFloat(yl[1], 2)}),`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      } else if (kind === "bands") {
        lines.push(
          `${indent}ax${sfx} = xm.plot_bands(`,
          `${inner}bs${sfx},`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      } else {
        lines.push(
          `${indent}ax${sfx} = xm.plot_dos(`,
          `${inner}dos${sfx},`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      }
    } else if (kind === "phonons") {
      lines.push(...formatPyNumberListAssign(indent, `qd${sfx}`, d.q_distances, 4));
      lines.push(...formatPy2DMatrixAssign(indent, `fq${sfx}`, d.frequencies, 4));
      if (Array.isArray(d.q_ticks) && d.q_ticks.length) {
        lines.push(...formatPyNumberListAssign(indent, `qt${sfx}`, d.q_ticks, 4));
        lines.push(...formatPyStringListAssign(indent, `ql${sfx}`, d.q_labels || []));
      }
      lines.push(
        `${indent}ph${sfx} = xm.PhononBandStructure(`,
        `${inner}q_distances=qd${sfx},`,
        `${inner}frequencies=fq${sfx},`
      );
      if (Array.isArray(d.q_ticks) && d.q_ticks.length) {
        lines.push(`${inner}q_ticks=qt${sfx},`, `${inner}q_labels=ql${sfx},`);
      }
      lines.push(
        `${indent})`,
        `${indent}ax${sfx} = xm.plot_phonon_bands(`,
        `${inner}ph${sfx},`,
        `${inner}unit=${pyQuote(params.unit || d.unit || "THz")},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "cohp") {
      lines.push(...formatPyNumberListAssign(indent, `ce${sfx}`, d.energies, 4));
      const keys = Object.keys(d.cohp || {});
      keys.forEach((k, kIdx) => {
        lines.push(...formatPyNumberListAssign(indent, `c_${kIdx}${sfx}`, d.cohp[k], 4));
      });
      lines.push(`${indent}cmap${sfx} = {`);
      keys.forEach((k, kIdx) => {
        lines.push(`${inner}${pyQuote(k.slice(0, 28))}: c_${kIdx}${sfx},`);
      });
      lines.push(
        `${indent}}`,
        `${indent}cohp${sfx} = xm.CohpData(`,
        `${inner}energies=ce${sfx},`,
        `${inner}cohp=cmap${sfx},`,
        `${inner}is_coop=${d.is_coop ? "True" : "False"},`,
        `${indent})`,
        `${indent}ax${sfx} = xm.plot_cohp(`,
        `${inner}cohp${sfx},`,
        `${inner}minus_cohp=${d.minus_cohp === false ? "False" : "True"},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "cv") {
      lines.push(...formatPyNumberListAssign(indent, `pot${sfx}`, d.potential || d.x, 4));
      lines.push(...formatPyNumberListAssign(indent, `cur${sfx}`, d.current || d.y, 4));
      lines.push(
        `${indent}ax${sfx} = xm.plot_cyclic_voltammetry(`,
        `${inner}pot${sfx},`,
        `${inner}cur${sfx},`,
        `${inner}convention=${pyQuote(params.convention || "iupac")},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "tafel") {
      lines.push(...formatPyNumberListAssign(indent, `eta${sfx}`, d.overpotential, 3));
      lines.push(...formatPyNumberListAssign(indent, `jd${sfx}`, d.current_density, 4));
      lines.push(
        `${indent}ax${sfx} = xm.plot_tafel(`,
        `${inner}eta${sfx},`,
        `${inner}jd${sfx},`,
        `${inner}unit=${pyQuote(d.unit || "mV")},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "battery") {
      lines.push(...formatPyNumberListAssign(indent, `cap${sfx}`, d.capacity || d.x, 3));
      lines.push(...formatPyNumberListAssign(indent, `vdis${sfx}`, d.voltage || d.y, 4));
      if (Array.isArray(d.charge_voltage)) {
        lines.push(...formatPyNumberListAssign(indent, `vchg${sfx}`, d.charge_voltage, 4));
      }
      lines.push(
        `${indent}ax${sfx} = xm.plot_battery_profile(`,
        `${inner}cap${sfx},`,
        `${inner}vdis${sfx},`
      );
      if (Array.isArray(d.charge_voltage)) {
        lines.push(`${inner}charge_voltage=vchg${sfx},`);
      }
      lines.push(`${inner}preset=${pyQuote(presetStr)},`);
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "dqdv") {
      lines.push(...formatPyNumberListAssign(indent, `v${sfx}`, d.voltage, 4));
      lines.push(...formatPyNumberListAssign(indent, `q${sfx}`, d.capacity, 3));
      lines.push(
        `${indent}ax${sfx} = xm.plot_dqdv(`,
        `${inner}v${sfx},`,
        `${inner}q${sfx},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "eos") {
      lines.push(...formatPyNumberListAssign(indent, `vol${sfx}`, d.volumes || d.x, 4));
      lines.push(...formatPyNumberListAssign(indent, `en${sfx}`, d.energies || d.y, 6));
      lines.push(
        `${indent}ax${sfx} = xm.plot_eos(`,
        `${inner}vol${sfx},`,
        `${inner}en${sfx},`,
        `${inner}energy_basis=${pyQuote(d.energy_basis || "cell")},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "hull_2d") {
      lines.push(...formatPyNumberListAssign(indent, `comp${sfx}`, d.compositions || d.x, 4));
      lines.push(...formatPyNumberListAssign(indent, `ef${sfx}`, d.energies || d.y, 4));
      if (Array.isArray(d.labels)) {
        lines.push(...formatPyStringListAssign(indent, `lbls${sfx}`, d.labels));
      }
      lines.push(
        `${indent}ax${sfx} = xm.plot_phase_diagram_2d(`,
        `${inner}comp${sfx},`,
        `${inner}ef${sfx},`
      );
      if (Array.isArray(d.labels)) lines.push(`${inner}labels=lbls${sfx},`);
      lines.push(`${inner}preset=${pyQuote(presetStr)},`);
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "volcano") {
      lines.push(...formatPyNumberListAssign(indent, `dg${sfx}`, d.descriptors, 4));
      lines.push(...formatPyNumberListAssign(indent, `act${sfx}`, d.activities, 4));
      if (Array.isArray(d.labels)) {
        lines.push(...formatPyStringListAssign(indent, `mlbls${sfx}`, d.labels));
      }
      lines.push(
        `${indent}ax${sfx} = xm.plot_volcano(`,
        `${inner}dg${sfx},`,
        `${inner}act${sfx},`
      );
      if (Array.isArray(d.labels)) lines.push(`${inner}labels=mlbls${sfx},`);
      lines.push(`${inner}preset=${pyQuote(presetStr)},`);
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "defect_formation") {
      lines.push(`${indent}defs${sfx} = {`);
      for (const [dName, states] of Object.entries(d.defects || {})) {
        lines.push(`${inner}${pyQuote(dName)}: [`);
        for (const st of states) {
          lines.push(
            `${inner}    (${Math.round(Number(st[0]))}, ${fmtPyFloat(st[1], 3)}),`
          );
        }
        lines.push(`${inner}],`);
      }
      lines.push(
        `${indent}}`,
        `${indent}ax${sfx} = xm.plot_defect_formation(`,
        `${inner}defs${sfx},`,
        `${inner}band_gap=${fmtPyFloat(d.band_gap || 1.12, 3)},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "reaction_profile" || kind === "neb") {
      lines.push(...formatPyNumberListAssign(indent, `rxn_e${sfx}`, d.energies, 4));
      if (d.is_neb || scene.plot_type === "plot_neb" || kind === "neb") {
        lines.push(
          `${indent}ax${sfx} = xm.plot_neb(`,
          `${inner}rxn_e${sfx},`,
          `${inner}unit=${pyQuote(d.unit || "eV")},`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      } else {
        if (Array.isArray(d.labels)) {
          lines.push(...formatPyStringListAssign(indent, `rlbls${sfx}`, d.labels));
        }
        lines.push(
          `${indent}ax${sfx} = xm.plot_reaction_profile(`,
          `${inner}rxn_e${sfx},`
        );
        if (Array.isArray(d.labels)) lines.push(`${inner}labels=rlbls${sfx},`);
        lines.push(
          `${inner}unit=${pyQuote(d.unit || "eV")},`,
          `${inner}preset=${pyQuote(presetStr)},`
        );
        pushTitleKw(lines);
        lines.push(`${indent})`);
      }
    } else if (kind === "ternary") {
      const comps = Array.isArray(d.compositions)
        ? d.compositions
        : [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
          ];
      lines.push(...formatPy2DMatrixAssign(indent, `tcomp${sfx}`, comps, 4));
      if (Array.isArray(d.energies)) {
        lines.push(...formatPyNumberListAssign(indent, `tef${sfx}`, d.energies, 4));
      }
      const corners = Array.isArray(d.corners) ? d.corners.slice(0, 3) : ["A", "B", "C"];
      lines.push(
        `${indent}ax${sfx} = xm.plot_ternary_phase_diagram(`,
        `${inner}tcomp${sfx},`
      );
      if (Array.isArray(d.energies)) lines.push(`${inner}tef${sfx},`);
      lines.push(
        `${inner}corners=(${corners.map((c) => pyQuote(String(c).slice(0, 12))).join(", ")}),`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "md_timeseries" || kind === "trajectory") {
      const xs = d.frameIndex || d.frame_index || d.x || [0, 1];
      const ys =
        d.deltaEnergyEv ||
        d.delta_energy_ev ||
        d.rmsdA ||
        d.rmsd_a ||
        d.y ||
        [0.0, 0.0];
      const [xS, yS] = subsamplePairForSnippet(xs, ys, 220);
      lines.push(...formatPyNumberListAssign(indent, `tx${sfx}`, xS, 3));
      lines.push(...formatPyNumberListAssign(indent, `ty${sfx}`, yS, 4));
      lines.push(
        `${indent}tspec${sfx} = xm.Spectrum(`,
        `${inner}x=tx${sfx},`,
        `${inner}y=ty${sfx},`,
        `${inner}kind="timeseries",`,
        `${inner}x_label="Trajectory Frame",`,
        `${inner}y_label=${pyQuote(d.y_label || "Metric")},`,
        `${indent})`,
        `${indent}ax${sfx} = xm.plot_spectrum(`,
        `${inner}tspec${sfx},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else if (kind === "rdf") {
      const [rs, gs] = subsamplePairForSnippet(d.r || d.x, d.g_r || d.y, 200);
      lines.push(...formatPyNumberListAssign(indent, `r${sfx}`, rs, 4));
      lines.push(...formatPyNumberListAssign(indent, `gr${sfx}`, gs, 4));
      lines.push(
        `${indent}ax${sfx} = xm.plot_rdf(`,
        `${inner}r${sfx},`,
        `${inner}gr${sfx},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    } else {
      // parity (or fallback xy scatter/parity)
      const yt = d.y_true || d.x || [0.0, 1.0];
      const yp = d.y_pred || d.y || [0.0, 1.0];
      lines.push(...formatPyNumberListAssign(indent, `yt${sfx}`, yt, 4));
      lines.push(...formatPyNumberListAssign(indent, `yp${sfx}`, yp, 4));
      lines.push(
        `${indent}ax${sfx} = xm.plot_parity(`,
        `${inner}yt${sfx},`,
        `${inner}yp${sfx},`,
        `${inner}unit=${pyQuote(d.unit || "eV")},`,
        `${inner}preset=${pyQuote(presetStr)},`
      );
      pushTitleKw(lines);
      lines.push(`${indent})`);
    }

    return lines;
  }

  function plot2DToPythonSnippetJS(datasetOrScene, optsInput) {
    const opts = Object.assign(
      { includeImports: true, preset: "classic", precise: false },
      optsInput || {}
    );
    const scene = normalizeSceneInputJS(datasetOrScene, opts);
    const presetStr = String(opts.preset || "classic");
    const preciseFlag = Boolean(opts.precise);
    const indent = opts.includeImports ? "    " : "";
    const out = [];

    if (opts.includeImports) {
      out.push("import xkcd_matchem as xm", "");
      if (Array.isArray(opts.guiOnlyTransforms) && opts.guiOnlyTransforms.length > 0) {
        for (const gt of opts.guiOnlyTransforms) {
          out.push(
            ...wrapPyCommentLines(
              "NOTE [GUI-ONLY OPERATION]: ",
              `${gt.target_id || "plot"} ${gt.operation}: ${gt.reason}`,
              ""
            )
          );
        }
      }
      const styleArgs = [`preset=${pyQuote(presetStr)}`];
      if (preciseFlag) styleArgs.push("precise=True");
      out.push(`with xm.xkcd_style(${styleArgs.join(", ")}):`);
    }

    out.push(...emitPlot2DBodyLinesJS(scene, indent, "", presetStr));
    return out.join("\n").trimEnd() + "\n";
  }

  function projectToPythonJS(projectInput, optsInput) {
    const proj = parseProjectObjectJS(projectInput);
    const opts = Object.assign({}, optsInput || {});
    const presetStr = String(opts.preset || proj.theme.preset || "classic");
    const preciseFlag =
      opts.precise != null ? Boolean(opts.precise) : Boolean(proj.theme.precise_mode);

    const lines = [
      ...wrapPyCommentLines(
        "Reproducible xkcd-matchem script for: ",
        proj.metadata.title || "Studio Project",
        ""
      ),
      "import xkcd_matchem as xm",
      "",
    ];

    if (proj.gui_only_transforms.length > 0) {
      for (const gt of proj.gui_only_transforms) {
        lines.push(
          ...wrapPyCommentLines(
            "NOTE [GUI-ONLY OPERATION]: ",
            `${gt.target_id} (${gt.operation}) - ${gt.reason}`,
            ""
          )
        );
      }
      lines.push("");
    }
    if (proj.raster_imports.length > 0) {
      for (const ri of proj.raster_imports) {
        lines.push(
          ...wrapPyCommentLines(
            "NOTE [GUI-ONLY RASTER IMPORT]: ",
            `External static image "${ri.name}" (${ri.width_px}x${ri.height_px}px) is not an editable scientific scene.`,
            ""
          )
        );
      }
      lines.push("");
    }

    const styleArgs = [`preset=${pyQuote(presetStr)}`];
    if (preciseFlag) styleArgs.push("precise=True");
    lines.push(`with xm.xkcd_style(${styleArgs.join(", ")}):`);
    let emittedBody = false;

    // Reconstruct structures via XMEditorSession if available, else xm.AtomsData
    const structIds = Object.keys(proj.structures);
    const structVarById = {};
    structIds.forEach((sid, idx) => {
      const sEntry = proj.structures[sid];
      const safeVar = `atoms_${idx + 1}`;
      structVarById[sid] = safeVar;
      if (
        root &&
        root.XMEditorSession &&
        typeof root.XMEditorSession.toPythonCodeJS === "function"
      ) {
        const subCode = root.XMEditorSession.toPythonCodeJS(sEntry, {
          varName: safeVar,
          includeImports: false,
          includePlot: false,
        });
        for (const ln of subCode.split(/\r?\n/)) {
          if (ln.trim()) lines.push(`    ${ln}`);
        }
      } else {
        const cur = sEntry.current_atoms || sEntry.pristine_atoms;
        lines.push(...formatPyStringListAssign("    ", `syms_${idx + 1}`, cur.symbols));
        lines.push(...formatPy2DMatrixAssign("    ", `pos_${idx + 1}`, cur.positions, 6));
        if (Array.isArray(cur.cell)) {
          lines.push(...formatPy2DMatrixAssign("    ", `cell_${idx + 1}`, cur.cell, 6));
        }
        lines.push(
          `    ${safeVar} = xm.AtomsData(`,
          `        symbols=syms_${idx + 1},`,
          `        positions=pos_${idx + 1},`
        );
        if (Array.isArray(cur.cell)) {
          lines.push(`        cell=cell_${idx + 1},`, `        pbc=(True, True, True),`);
        }
        lines.push(`    )`);
      }
      emittedBody = true;
    });

    // Reconstruct 3D/2D structure & 2D plot scenes
    let lastAxVar = "";
    const dsEntries = Object.entries(proj.datasets);
    if (proj.scenes.length > 0) {
      proj.scenes.forEach((sc, idx) => {
        const sfx = `_${idx + 1}`;
        if (sc.kind === "plot_2d" && proj.datasets[sc.source_id]) {
          const ds = proj.datasets[sc.source_id];
          const mergedScene = normalizeSceneInputJS(
            Object.assign({}, ds, { title: sc.title || ds.name, params: sc.params }),
            {}
          );
          lines.push(...emitPlot2DBodyLinesJS(mergedScene, "    ", sfx, presetStr));
          if (mergedScene.kind !== "bands_dos") lastAxVar = `ax${sfx}`;
          emittedBody = true;
        } else if (
          (sc.kind === "structure_3d" || sc.kind === "structure_2d") &&
          structVarById[sc.source_id]
        ) {
          const stVar = structVarById[sc.source_id];
          if (sc.kind === "structure_2d") {
            lines.push(
              `    ax${sfx} = xm.plot_molecule(`,
              `        ${stVar},`,
              `        mode="2d",`,
              `        preset=${pyQuote(presetStr)},`,
              `    )`
            );
          } else {
            lines.push(
              `    ax${sfx} = xm.plot_crystal(`,
              `        ${stVar},`,
              `        preset=${pyQuote(presetStr)},`,
              `    )`
            );
          }
          lastAxVar = `ax${sfx}`;
          emittedBody = true;
        }
      });
    } else if (dsEntries.length > 0) {
      dsEntries.forEach(([, ds], idx) => {
        const sfx = `_${idx + 1}`;
        const mergedScene = normalizeSceneInputJS(ds, {});
        lines.push(...emitPlot2DBodyLinesJS(mergedScene, "    ", sfx, presetStr));
        if (mergedScene.kind !== "bands_dos") lastAxVar = `ax${sfx}`;
        emittedBody = true;
      });
    }

    if (Array.isArray(proj.composition.characters) && proj.composition.characters.length > 0 && lastAxVar) {
      for (const ch of proj.composition.characters) {
        if (!ch || typeof ch !== "object") continue;
        const xy = Array.isArray(ch.xy) ? ch.xy : [0.18, 0.12];
        lines.push(
          `    xm.draw_stick_scientist(`,
          `        ${lastAxVar},`,
          `        xy=(${fmtPyFloat(xy[0], 3)}, ${fmtPyFloat(xy[1], 3)}),`,
          `        character=${pyQuote(String(ch.character || "cueball").slice(0, 24))},`,
          `        pose=${pyQuote(String(ch.pose || "stand").slice(0, 24))},`
        );
        if (ch.speech) {
          lines.push(...formatPyStringAssignOrKw("        ", "speech", String(ch.speech), true));
        }
        lines.push(`    )`);
      }
    }

    if (!emittedBody) {
      lines.push("    pass");
    }
    return lines.join("\n").trimEnd() + "\n";
  }

  // ---------------------------------------------------------------------------
  // 6. Public Export Surface (globalThis / window / CommonJS)
  // ---------------------------------------------------------------------------

  const XMPlots2D = {
    PROJECT_SCHEMA_VERSION,
    CODATA2022,
    BUILT_IN_CROMER_MANN,
    THEME_PRESETS,
    PALETTES,
    PLOT_FAMILIES_2D,
    SUPPORTED_DATASET_KINDS,
    SUPPORTED_SCENE_KINDS,
    getThemePresetJS,
    getPaletteJS,
    strokeWeightsJS,
    relativeLuminanceJS,
    wcagContrastRatioJS,
    isDarkBackgroundJS,
    ensureWcagColorJS,
    themeSeriesColorJS,
    themeMutedGuideJS,
    resolvePlotThemeJS,
    atomicFormFactorJS,
    broadenSpectrumJS,
    computeXRDJS,
    expandNMRMultipletJS,
    computeShirleyBackgroundJS,
    birchMurnaghanEnergyJS,
    birchMurnaghanPressureJS,
    fitBirchMurnaghanJS,
    computeLowerHull2DJS,
    computeDefectEnvelopeJS,
    computeDqDvJS,
    computeTrajectoryMetricsJS,
    parse2DFileJS,
    getCurated2DDatasetsJS,
    getCurated2DDatasetJS,
    layoutPlot2DSceneJS,
    renderPlot2DCanvasJS,
    renderTrajectorySparklineCanvasJS,
    exportPlot2DSVGJS,
    buildProjectObjectJS,
    parseProjectObjectJS,
    plot2DToPythonSnippetJS,
    projectToPythonJS,
  };

  root.XMPlots2D = XMPlots2D;
  if (typeof window !== "undefined") {
    window.XMPlots2D = XMPlots2D;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = XMPlots2D;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
