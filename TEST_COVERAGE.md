# Test Coverage Report

Last updated: 2026-12-23

## Coverage Summary

Overall coverage: 49%

## Detailed Coverage

```
/home/runner/work/cultivars-engine/cultivars-engine/.venv/lib/python3.14/site-packages/pytest_asyncio/plugin.py:306: PytestDeprecationWarning: The configuration option "asyncio_default_fixture_loop_scope" is unset.
The event loop scope for asynchronous fixtures will default to the fixture scope. Future versions of pytest-asyncio will default the loop scope for asynchronous fixtures to "function" scope. Set the default fixture loop scope explicitly in order to avoid unexpected behavior in the future. Valid fixture loop scopes are: "function", "class", "module", "package", "session". Set it to "fixture-scope" to keep the current behavior.

  warnings.warn(PytestDeprecationWarning(_DEFAULT_FIXTURE_LOOP_SCOPE_UNSET))
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/runner/work/cultivars-engine/cultivars-engine
configfile: pyproject.toml
plugins: anyio-4.16.0, hypothesis-6.177.3, mock-3.17.0, cov-7.1.0, platformdirs-4.16.0, asyncio-1.5.0
asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collected 176 items

src/cultivars_engine/__init__.py .                                       [  0%]
src/cultivars_engine/_core/_containers.py ...                            [  2%]
src/cultivars_engine/_core/_converters.py ...                            [  3%]
src/cultivars_engine/_core/_estimators.py .............................. [ 21%]
..............................                                           [ 38%]
src/cultivars_engine/_core/_loaders.py .                                 [ 38%]
src/cultivars_engine/_core/_matrices.py ........                         [ 43%]
src/cultivars_engine/_core/_polynomials.py ...                           [ 44%]
src/cultivars_engine/_core/_recursions.py .                              [ 45%]
src/cultivars_engine/_core/_reparams.py ...                              [ 47%]
src/cultivars_engine/_core/_samplers.py ..                               [ 48%]
src/cultivars_engine/_core/_scores.py .....                              [ 51%]
src/cultivars_engine/_core/_spectra.py .........                         [ 56%]
src/cultivars_engine/_core/_transforms.py ..........                     [ 61%]
src/cultivars_engine/_core/_validators.py ....................           [ 73%]
src/cultivars_engine/_core/_wavelets.py ...........                      [ 79%]
src/cultivars_engine/_internals/_assessments.py .......                  [ 83%]
src/cultivars_engine/_internals/_chains.py .                             [ 84%]
src/cultivars_engine/_internals/_coefficients.py .                       [ 84%]
src/cultivars_engine/_internals/_covariances.py .                        [ 85%]
src/cultivars_engine/_internals/_engines.py .                            [ 85%]
src/cultivars_engine/_internals/_filters.py .                            [ 86%]
src/cultivars_engine/_internals/_layouts.py .                            [ 86%]
src/cultivars_engine/_internals/_predictors.py ....                      [ 89%]
src/cultivars_engine/_internals/_priors.py ......                        [ 92%]
src/cultivars_engine/_internals/_simulators.py .....                     [ 95%]
src/cultivars_engine/_internals/_smoothers.py .                          [ 96%]
src/cultivars_engine/_internals/_systems.py .                            [ 96%]
src/cultivars_engine/typing/__init__.py .                                [ 97%]
src/cultivars_engine/warnings.py .....                                   [100%]

================================ tests coverage ================================
_______________ coverage: platform linux, python 3.14.4-final-0 ________________

Name                                                 Stmts   Miss  Cover   Missing
----------------------------------------------------------------------------------
src/cultivars_engine/__about__.py                       10      0   100%
src/cultivars_engine/__init__.py                         3      0   100%
src/cultivars_engine/_core/__init__.py                   3      0   100%
src/cultivars_engine/_core/_containers.py              186     93    50%   65, 99, 104, 106, 111, 117-132, 136-138, 170-181, 193, 225, 251, 264-269, 309, 311, 375, 389-399, 414-426, 437-450, 459-496, 510-520, 534-536, 548
src/cultivars_engine/_core/_converters.py              114     73    36%   79, 85-88, 118-125, 149-154, 173-175, 187-189, 228-255, 271, 296, 300, 305, 321-336, 343-345, 350-353
src/cultivars_engine/_core/_defaults.py                158      0   100%
src/cultivars_engine/_core/_estimators.py             1235    423    66%   179, 189-190, 213, 239-257, 273-276, 309, 324-327, 334-347, 410-437, 462-477, 500-517, 541-544, 579-611, 623-624, 658, 667, 737, 748, 766, 814-860, 894, 962, 1014, 1047, 1081, 1089, 1125, 1129-1130, 1177, 1191-1194, 1199-1200, 1205, 1210, 1264, 1353-1354, 1429, 1489, 1492, 1494, 1523-1528, 1583, 1589-1591, 1597-1598, 1647, 1707, 1714-1716, 1719-1720, 1726, 1776-1777, 1807, 1818, 1820, 1828-1833, 1866, 1872, 1893, 1899-1900, 1924-1958, 1992, 1994-1997, 2008, 2010, 2068, 2070, 2113-2129, 2156-2187, 2204-2221, 2235-2262, 2344-2359, 2373-2377, 2404, 2408, 2531, 2587, 2634, 2653, 2722, 2731, 2737, 2789, 2837, 2847, 3015, 3021, 3025-3026, 3075-3085, 3237-3238, 3277, 3330, 3337, 3339, 3342-3343, 3351, 3442-3443
src/cultivars_engine/_core/_loaders.py                   7      0   100%
src/cultivars_engine/_core/_mappings.py                 34      0   100%
src/cultivars_engine/_core/_matrices.py                341    230    33%   97, 122-126, 147-148, 212, 246, 248, 270-278, 323, 345, 348, 360-365, 369, 399-411, 432-435, 465-481, 506-525, 542-551, 575-594, 599-603, 639-688, 708-709, 716, 726-735, 749-769, 779, 802-850, 875-908, 915-918, 943
src/cultivars_engine/_core/_notes.py                    18      0   100%
src/cultivars_engine/_core/_polynomials.py              93     51    45%   73, 100-111, 144-163, 195, 197, 199-206, 245, 248, 252, 277-279, 294-297, 315-319
src/cultivars_engine/_core/_protocols.py                61      0   100%
src/cultivars_engine/_core/_recursions.py               70     52    26%   68-84, 113-128, 152-157, 186-199
src/cultivars_engine/_core/_reparams.py                 46      5    89%   94, 112, 131, 137, 142
src/cultivars_engine/_core/_rotations.py                78     70    10%   59-61, 98-128, 178-229
src/cultivars_engine/_core/_samplers.py                357    307    14%   98-107, 122, 140-150, 166-216, 236-254, 276-325, 369-411, 428-429, 458-468, 496-507, 547-568, 598-600, 646-665, 702-704, 743-764, 804-824, 890-932, 960-963, 993-1013, 1053-1073, 1152, 1156-1157, 1162
src/cultivars_engine/_core/_scales.py                   11      8    27%   30-37
src/cultivars_engine/_core/_scores.py                   68     19    72%   63, 68, 125-133, 155-160, 231, 233
src/cultivars_engine/_core/_spectra.py                  97     38    61%   89, 115-129, 154-165, 187-192, 374-380, 402-406
src/cultivars_engine/_core/_transforms.py              125     33    74%   62, 89, 92, 115-126, 136-139, 168, 206, 210, 242, 279, 281, 285, 304-309, 435
src/cultivars_engine/_core/_types.py                    43      1    98%   40
src/cultivars_engine/_core/_validators.py              451    219    51%   103, 105, 126, 131, 133, 152-159, 180, 183, 228, 289-292, 314, 318, 320, 322, 355, 361, 363, 368, 422, 427, 434, 439, 481, 487-490, 495, 500, 502, 507, 509, 513, 560, 565, 568-569, 575, 584-585, 617-636, 658-669, 685-692, 714-738, 773-788, 827-876, 903-921, 945-956, 965-966, 1004, 1006, 1008, 1029-1032, 1041, 1043, 1046, 1051, 1056, 1081, 1084, 1086, 1091, 1119, 1122, 1148-1150, 1152, 1185, 1190, 1229, 1234, 1265, 1270, 1272, 1276, 1281, 1283, 1311-1312, 1314, 1316, 1318, 1349, 1353, 1356, 1367, 1402, 1404, 1438, 1444, 1449, 1451, 1453, 1483, 1491-1492, 1522, 1535-1544, 1567, 1569, 1572, 1583-1585
src/cultivars_engine/_core/_wavelets.py                124      4    97%   71, 284-286
src/cultivars_engine/_internals/__init__.py              2      0   100%
src/cultivars_engine/_internals/_assessments.py         61      6    90%   303, 305, 315, 394, 447, 533
src/cultivars_engine/_internals/_chains.py              89      8    91%   316, 326-327, 435-436, 438, 443, 468
src/cultivars_engine/_internals/_coefficients.py        13      0   100%
src/cultivars_engine/_internals/_covariances.py        142     69    51%   163, 172, 187-190, 227, 230, 232, 269-285, 301, 356, 365, 375, 387, 397, 411-414, 423-428, 450-466, 486-507
src/cultivars_engine/_internals/_emitters.py           150    130    13%   89-90, 126-188, 226-237, 270-301, 336-366, 399-403, 438-478, 514-528
src/cultivars_engine/_internals/_engines.py             84      8    90%   86, 151, 153, 155, 182, 184, 188, 261
src/cultivars_engine/_internals/_filters.py             41      8    80%   120, 122, 129-133, 146
src/cultivars_engine/_internals/_fits.py               772     15    98%   285, 290, 350-352, 871, 876, 881, 907, 912, 974, 979, 984, 1630, 1734
src/cultivars_engine/_internals/_inferences.py          35     10    71%   70, 75, 80, 85, 90, 102, 110, 124, 137, 149
src/cultivars_engine/_internals/_layouts.py             29      1    97%   134
src/cultivars_engine/_internals/_levels.py              28      3    89%   102, 111, 120
src/cultivars_engine/_internals/_means.py              111     50    55%   163, 171, 202, 211, 223-225, 236-238, 246-248, 260-266, 323, 332, 341, 356-360, 371-382, 397-411, 422-423
src/cultivars_engine/_internals/_mixins.py             539    309    43%   76-77, 114, 119, 124, 144, 179, 187, 191, 220-221, 229, 244, 255, 284, 289, 323-339, 371-399, 440, 445, 450, 543, 556, 566, 579, 594-597, 613, 619-624, 628, 634, 638, 650, 664-666, 684-690, 709-713, 718, 723, 728, 733, 745-747, 766-773, 809-812, 828-839, 853, 873-891, 917-927, 954-972, 991-996, 1116, 1120, 1141, 1145, 1150, 1155, 1169, 1174, 1193-1208, 1237-1239, 1270-1274, 1294-1296, 1321-1323, 1344-1360, 1390-1402, 1421-1426, 1459-1466, 1481, 1486, 1491, 1497, 1509, 1525, 1540, 1552, 1564, 1569, 1585, 1615, 1619, 1623-1634, 1654-1665, 1696-1724, 1776, 1791-1793, 1797, 1815-1817, 1850-1867, 1894-1910
src/cultivars_engine/_internals/_models.py            2833   2293    19%   326, 331, 343-344, 352, 388-397, 402, 407, 412, 423-434, 456-472, 487-491, 505, 534-542, 547, 552, 565-586, 601-606, 653-666, 674, 679, 684, 689, 701-745, 759-767, 812-815, 820, 825, 830, 835, 861-875, 918-927, 935, 940, 948-987, 1006-1013, 1063-1065, 1072, 1080-1085, 1098-1103, 1148-1155, 1160, 1165, 1189-1196, 1243-1257, 1262, 1267, 1282-1309, 1364-1375, 1380, 1385, 1390, 1395, 1400, 1421-1428, 1453-1474, 1496-1502, 1521-1527, 1543-1546, 1557, 1561, 1574, 1617-1652, 1694-1784, 1829-1847, 1866-1867, 1875, 1880, 1885, 1901-1945, 1980-1989, 1994, 1999, 2004, 2019-2051, 2069-2075, 2118, 2123, 2158-2172, 2206-2215, 2220, 2225, 2233, 2246, 2251, 2256, 2261, 2266, 2278, 2283, 2294, 2308, 2312-2313, 2333-2340, 2356-2357, 2376-2389, 2421-2443, 2454-2457, 2461-2470, 2502-2534, 2591-2606, 2615, 2620, 2625, 2630, 2635, 2640, 2651, 2655-2658, 2671-2675, 2692-2707, 2757-2766, 2774, 2779, 2784, 2789, 2794, 2805, 2809-2815, 2828-2829, 2846-2861, 2865-2875, 2966-3006, 3011, 3016, 3021, 3026, 3031, 3036, 3041, 3050, 3055, 3075-3120, 3162-3184, 3207-3235, 3286-3296, 3321-3332, 3378, 3428-3459, 3468, 3473, 3478, 3483, 3502-3509, 3529-3536, 3581-3590, 3601-3639, 3694-3702, 3707, 3718-3744, 3763-3777, 3845-3856, 3872, 3889, 3909, 3946-3957, 3991-4008, 4044-4113, 4169, 4182, 4203-4226, 4245-4271, 4331-4346, 4351, 4383-4420, 4446-4530, 4573-4601, 4659, 4663-4664, 4692-4703, 4730-4747, 4786-4857, 4903-4963, 5019-5027, 5032, 5037, 5042, 5093-5111, 5120, 5125, 5130, 5135, 5148-5152, 5165-5181, 5195-5209, 5233-5244, 5260-5274, 5291-5322, 5349-5356, 5382-5448, 5514-5532, 5537, 5549-5554, 5568-5573, 5586-5590, 5624-5712, 5780-5813, 5835-5851, 5870-5883, 5888, 5910-5919, 5940-5955, 5984-5991, 6013-6021, 6082-6165, 6226-6236, 6266-6284, 6323-6373, 6426-6449, 6477-6535, 6589-6604, 6609, 6614, 6619, 6627-6639, 6692-6706, 6711, 6716, 6721, 6726, 6730, 6735, 6768-6791, 6810, 6828, 6837, 6858-6861, 6879-6885, 6902-6913, 6925-6926, 6941-6947, 6960-6966, 6999-7023, 7047-7112, 7148-7167, 7196-7200, 7205, 7234, 7259-7306, 7349-7383, 7388, 7393, 7411-7432, 7487-7509, 7514, 7519, 7524, 7529, 7545, 7557, 7580-7608, 7619-7630, 7642-7650, 7663-7676, 7701-7717, 7731-7735, 7746-7748, 7756-7763, 7779-7790, 7814-7841, 7877-7891, 7966-8051, 8078-8086, 8124-8129, 8134, 8139, 8143, 8151-8168, 8223-8245, 8250, 8255, 8260, 8292-8408
src/cultivars_engine/_internals/_moments.py             39      0   100%
src/cultivars_engine/_internals/_objectives.py         746    385    48%   120, 250, 255, 260, 264, 276-278, 296-303, 324-327, 364, 369-371, 375, 389-394, 416-418, 430-431, 449-452, 492, 496, 510-514, 531, 546, 564-569, 605, 610, 614, 626, 637, 675-679, 716-734, 756-757, 782-791, 819-820, 842, 865-868, 924, 936, 950-953, 965-966, 980-982, 999-1006, 1063, 1075, 1086-1089, 1101-1102, 1118-1122, 1133, 1178, 1190, 1201-1203, 1215, 1228-1240, 1289-1297, 1301-1308, 1322, 1335-1351, 1398-1400, 1417, 1430-1440, 1472-1474, 1490, 1503-1510, 1541-1542, 1546-1557, 1572-1592, 1613-1623, 1656-1691, 1703-1717, 1730-1738, 1787-1791, 1806-1812, 1868, 1880, 1893-1905, 1936, 1940-1952, 1967, 1986-1997, 2033, 2037-2044, 2056-2064, 2083, 2110, 2122, 2135-2152, 2194, 2198, 2207-2215, 2227, 2246-2260
src/cultivars_engine/_internals/_parameters.py         161      4    98%   514, 523, 532, 613
src/cultivars_engine/_internals/_posteriors.py         342    158    54%   125, 231-236, 395, 445-468, 494, 498, 507-512, 526, 543, 553, 570, 580, 589, 598, 634-654, 683-700, 711-712, 737-786, 886, 907, 919, 934, 947, 956, 965, 975, 991, 1022-1037, 1047-1048, 1071-1090, 1236-1249, 1261, 1265, 1284-1285, 1309, 1319, 1329, 1342, 1353, 1385-1396, 1422-1428, 1443-1450
src/cultivars_engine/_internals/_predictors.py          57      3    95%   133, 148, 337
src/cultivars_engine/_internals/_priors.py             155     29    81%   258, 376, 411, 550-558, 619, 704, 721, 740-747, 760-763, 975, 1058
src/cultivars_engine/_internals/_results.py            664    244    63%   156, 161, 166, 171, 585-589, 594, 608, 618-621, 694, 712-717, 728, 732-738, 747, 757, 761-762, 785, 812, 935-936, 963-966, 976, 981, 986, 998, 1002, 1007-1015, 1035, 1044-1045, 1058, 1155-1160, 1293, 1353-1354, 1363, 1368, 1373, 1385, 1401-1413, 1446-1448, 1462-1464, 1497-1552, 1567-1582, 1601, 1610, 1618, 1629-1630, 1652, 1732, 1736, 1741, 1755-1770, 1838, 1851, 1877-1878, 1883, 1887-1889, 1905-1913, 1928-1931, 1948-1955, 1978-1995, 2032-2038, 2070-2078, 2108-2109, 2135-2155, 2180-2181, 2198-2205, 2221-2227
src/cultivars_engine/_internals/_selections.py         186     80    57%   144, 158-163, 178, 188, 204-205, 214-215, 318, 329, 357-424, 513, 539-554, 579-580, 596-604, 682-684, 693, 702, 716-718, 727-746
src/cultivars_engine/_internals/_simulators.py         207    110    47%   188-208, 247-270, 310-331, 387, 391, 419-422, 472-518, 567, 584, 634
src/cultivars_engine/_internals/_smoothers.py           27      1    96%   107
src/cultivars_engine/_internals/_solutions.py           39      1    97%   139
src/cultivars_engine/_internals/_solvers.py            190    166    13%   99-108, 123-124, 169-213, 254-280, 326-355, 407-439, 477-518, 551-600
src/cultivars_engine/_internals/_specifications.py      25      5    80%   169, 183, 195, 210, 222
src/cultivars_engine/_internals/_states.py              47      0   100%
src/cultivars_engine/_internals/_substrates.py         860    640    26%   106, 112, 124, 136, 149, 235-289, 312-320, 340-349, 361-366, 373, 378, 383, 399, 413-418, 432-494, 521-523, 544-545, 559-589, 605-620, 637-641, 655-669, 689-698, 723-735, 786-820, 839-850, 871-875, 950-981, 986, 991, 996, 1001, 1006, 1011, 1016, 1021, 1026, 1045-1053, 1064-1066, 1082-1083, 1102, 1114, 1126, 1146-1156, 1168, 1180, 1280, 1290, 1292, 1294, 1298, 1305, 1320, 1325, 1330, 1347, 1351, 1368-1369, 1396-1402, 1423-1438, 1459-1481, 1504-1505, 1515-1523, 1534-1541, 1574-1604, 1631-1644, 1672-1679, 1714-1731, 1747, 1768, 1791, 1875, 1877, 1879, 1892-1917, 1925, 1991-2070, 2123-2149, 2225-2278, 2283, 2288, 2293, 2298, 2315-2405, 2431-2438, 2450
src/cultivars_engine/_internals/_systems.py             84     21    75%   134-141, 158-175
src/cultivars_engine/_internals/_tests.py              261    117    55%   187, 192, 209-222, 238-261, 330-336, 350, 354, 358, 362, 397, 401, 405-406, 458, 525-537, 541-543, 547-551, 555, 559, 563-564, 568, 578, 612, 616, 672, 676, 795-827, 846, 851, 862-868, 873, 882, 893-894, 903-964
src/cultivars_engine/exceptions.py                       6      0   100%
src/cultivars_engine/summary.py                          7      0   100%
src/cultivars_engine/typing/__init__.py                  3      0   100%
src/cultivars_engine/warnings.py                         6      0   100%
----------------------------------------------------------------------------------
TOTAL                                                12774   6500    49%
Coverage HTML written to dir htmlcov
Coverage XML written to file coverage.xml
============================= 176 passed in 6.59s ==============================
```

## Running Test Coverage Locally

To run the test suite with coverage:

```bash
pytest --doctest-modules src/cultivars_engine --cov=src/cultivars_engine
```

For a detailed HTML report:

```bash
pytest --doctest-modules src/cultivars_engine --cov=src/cultivars_engine --cov-report=html
```

Then open `htmlcov/index.html` in your browser to view the report.

## Coverage Goals

- Maintain at least 80% overall coverage
- All public APIs should have 100% coverage
- Focus on testing edge cases and error conditions
