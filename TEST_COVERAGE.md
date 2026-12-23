# Test Coverage Report

Last updated: 2026-12-22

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
src/cultivars_engine/_core/_defaults.py                146      0   100%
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
src/cultivars_engine/_core/_validators.py              449    219    51%   103, 105, 126, 131, 133, 152-159, 180, 183, 228, 289-292, 314, 318, 320, 322, 355, 361, 363, 368, 416, 421, 423, 428, 470, 476-479, 484, 489, 491, 496, 498, 502, 549, 554, 557-558, 564, 573-574, 606-625, 647-658, 674-681, 703-727, 762-777, 816-865, 892-910, 934-945, 954-955, 993, 995, 997, 1018-1021, 1030, 1032, 1035, 1040, 1045, 1070, 1073, 1075, 1080, 1108, 1111, 1137-1139, 1141, 1174, 1179, 1218, 1223, 1254, 1259, 1261, 1265, 1270, 1272, 1300-1301, 1303, 1305, 1307, 1338, 1342, 1345, 1356, 1391, 1393, 1427, 1433, 1438, 1440, 1442, 1472, 1480-1481, 1511, 1524-1533, 1556, 1558, 1561, 1572-1574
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
src/cultivars_engine/_internals/_mixins.py             539    309    43%   76-77, 114, 119, 124, 144, 179, 187, 191, 220-221, 229, 244, 255, 284, 289, 307-323, 355-383, 424, 429, 434, 527, 540, 550, 563, 578-581, 597, 603-608, 612, 618, 622, 634, 648-650, 668-674, 693-697, 702, 707, 712, 717, 729-731, 750-757, 793-796, 812-823, 837, 857-875, 901-911, 938-956, 975-980, 1100, 1104, 1125, 1129, 1134, 1139, 1153, 1158, 1177-1192, 1221-1223, 1254-1258, 1278-1280, 1305-1307, 1328-1344, 1374-1386, 1405-1410, 1443-1450, 1465, 1470, 1475, 1481, 1493, 1509, 1524, 1536, 1548, 1553, 1569, 1599, 1603, 1607-1618, 1638-1649, 1680-1708, 1760, 1775-1777, 1781, 1799-1801, 1834-1851, 1878-1894
src/cultivars_engine/_internals/_models.py            2817   2285    19%   320, 325, 337-338, 346, 382-391, 396, 401, 406, 417-428, 450-466, 481-485, 499, 528-536, 541, 546, 559-580, 595-600, 647-660, 668, 673, 678, 683, 695-739, 753-761, 806-809, 814, 819, 824, 829, 848-862, 905-914, 922, 927, 935-974, 993-1000, 1050-1052, 1059, 1067-1072, 1085-1090, 1135-1142, 1147, 1152, 1176-1183, 1230-1244, 1249, 1254, 1269-1296, 1351-1362, 1367, 1372, 1393-1400, 1425-1446, 1468-1474, 1493-1499, 1515-1518, 1529, 1533, 1546, 1589-1624, 1666-1756, 1801-1815, 1822, 1827, 1832, 1848-1892, 1927-1931, 1936, 1941, 1946, 1961-1993, 2011-2017, 2060, 2065, 2100-2114, 2148-2157, 2162, 2167, 2175, 2188, 2193, 2198, 2203, 2208, 2220, 2225, 2236, 2250, 2254-2255, 2275-2282, 2298-2299, 2318-2331, 2363-2385, 2396-2399, 2403-2412, 2444-2476, 2533-2548, 2557, 2562, 2567, 2572, 2577, 2582, 2593, 2597-2600, 2613-2617, 2634-2649, 2699-2708, 2716, 2721, 2726, 2731, 2736, 2747, 2751-2757, 2770-2771, 2788-2803, 2807-2817, 2908-2948, 2953, 2958, 2963, 2968, 2973, 2978, 2983, 2992, 2997, 3017-3062, 3104-3126, 3149-3177, 3228-3238, 3263-3274, 3320, 3370-3401, 3410, 3415, 3420, 3425, 3444-3451, 3471-3478, 3523-3532, 3543-3581, 3636-3644, 3649, 3660-3686, 3705-3719, 3787-3798, 3814, 3831, 3851, 3888-3899, 3933-3950, 3986-4055, 4111, 4124, 4145-4168, 4187-4213, 4273-4288, 4293, 4325-4362, 4388-4472, 4515-4543, 4601, 4605-4606, 4634-4645, 4672-4689, 4717-4788, 4834-4894, 4950-4958, 4963, 4968, 4973, 5024-5042, 5051, 5056, 5061, 5066, 5079-5083, 5096-5112, 5126-5140, 5164-5175, 5191-5205, 5222-5253, 5280-5287, 5313-5379, 5445-5463, 5468, 5480-5485, 5499-5504, 5517-5521, 5555-5643, 5711-5744, 5766-5782, 5801-5814, 5819, 5841-5850, 5871-5886, 5915-5922, 5944-5952, 6013-6096, 6157-6167, 6197-6215, 6245-6293, 6346-6369, 6397-6455, 6509-6524, 6529, 6534, 6539, 6547-6559, 6612-6626, 6631, 6636, 6641, 6646, 6650, 6655, 6688-6711, 6730, 6748, 6757, 6778-6781, 6799-6805, 6822-6833, 6845-6846, 6861-6867, 6880-6886, 6919-6943, 6967-7032, 7068-7087, 7116-7120, 7125, 7154, 7179-7226, 7269-7303, 7308, 7313, 7331-7352, 7407-7429, 7434, 7439, 7444, 7449, 7465, 7477, 7500-7528, 7539-7550, 7562-7570, 7583-7596, 7621-7637, 7651-7655, 7666-7668, 7676-7683, 7699-7710, 7734-7761, 7797-7811, 7886-7971, 7998-8006, 8044-8049, 8054, 8059, 8063, 8071-8088, 8143-8164, 8169, 8174, 8179, 8211-8327
src/cultivars_engine/_internals/_moments.py             39      0   100%
src/cultivars_engine/_internals/_objectives.py         746    385    48%   120, 250, 255, 260, 264, 276-278, 296-303, 324-327, 364, 369-371, 375, 389-394, 416-418, 430-431, 449-452, 492, 496, 510-514, 531, 546, 564-569, 605, 610, 614, 626, 637, 675-679, 716-734, 756-757, 782-791, 819-820, 842, 865-868, 924, 936, 950-953, 965-966, 980-982, 999-1006, 1063, 1075, 1086-1089, 1101-1102, 1118-1122, 1133, 1178, 1190, 1201-1203, 1215, 1228-1240, 1289-1297, 1301-1308, 1322, 1335-1351, 1398-1400, 1417, 1430-1440, 1472-1474, 1490, 1503-1510, 1541-1542, 1546-1557, 1572-1592, 1613-1623, 1656-1691, 1703-1717, 1730-1738, 1787-1791, 1806-1812, 1868, 1880, 1893-1905, 1936, 1940-1952, 1967, 1986-1997, 2033, 2037-2044, 2056-2064, 2083, 2110, 2122, 2135-2152, 2194, 2198, 2207-2215, 2227, 2246-2260
src/cultivars_engine/_internals/_parameters.py         161      4    98%   514, 523, 532, 613
src/cultivars_engine/_internals/_posteriors.py         342    158    54%   125, 231-236, 395, 445-468, 494, 498, 507-512, 526, 543, 553, 570, 580, 589, 598, 634-654, 683-700, 711-712, 737-786, 886, 907, 919, 934, 947, 956, 965, 975, 991, 1022-1037, 1047-1048, 1071-1090, 1236-1249, 1261, 1265, 1284-1285, 1309, 1319, 1329, 1342, 1353, 1385-1396, 1422-1428, 1443-1450
src/cultivars_engine/_internals/_predictors.py          57      3    95%   133, 148, 337
src/cultivars_engine/_internals/_priors.py             155     29    81%   258, 376, 411, 550-558, 619, 704, 721, 740-747, 760-763, 975, 1058
src/cultivars_engine/_internals/_results.py            664    244    63%   156, 161, 166, 171, 585-589, 594, 608, 618-621, 694, 712-717, 728, 732-738, 747, 756, 760-761, 784, 811, 934-935, 962-965, 975, 980, 985, 997, 1001, 1006-1014, 1034, 1043-1044, 1057, 1154-1159, 1292, 1352-1353, 1362, 1367, 1372, 1384, 1400-1412, 1445-1447, 1461-1463, 1496-1551, 1566-1581, 1600, 1609, 1617, 1628-1629, 1651, 1731, 1735, 1740, 1754-1769, 1837, 1842, 1868-1869, 1874, 1878-1880, 1896-1904, 1919-1922, 1939-1946, 1969-1986, 2023-2029, 2061-2069, 2099-2100, 2126-2146, 2171-2172, 2189-2196, 2212-2218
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
TOTAL                                                12744   6492    49%
Coverage HTML written to dir htmlcov
Coverage XML written to file coverage.xml
============================= 176 passed in 6.77s ==============================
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
