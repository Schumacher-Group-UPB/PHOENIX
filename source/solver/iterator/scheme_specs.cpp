/**
 * @file scheme_specs.cpp
 * @brief The coefficient data of every registered Runge-Kutta scheme, host-only.
 */

#include "solver/iterator/scheme_specs.hpp"

#include <map>
#include <stdexcept>

namespace PHOENIX {

namespace {

/**
 * @brief Builds the `NSRK78` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `NSRK78`.
 */
SchemeSpec makeNSRK78() {
    SchemeSpec spec;
    spec.tableau.order = 8;
    spec.tableau.embedded_order = 7;
    spec.tableau.c = { 0.0, 0.001, 0.1111111111, 0.1666666667, 0.4166666667, 0.5,
                       0.8333333333, 0.1666666667, 0.6666666667, 0.76, 0.84, 1.0, 1.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 1000.0 },
        { -491.0 / 81.0, 500.0 / 81.0 },
        { 1.0 / 24.0, 0.0, 1.0 / 8.0 },
        { 5.0 / 12.0, 0.0, -25.0 / 16.0, 25.0 / 16.0 },
        { 1.0 / 20.0, 0.0, 0.0, 1.0 / 4.0, 1.0 / 5.0 },
        { -43.0 / 180.0, 0.0, 0.0, 127.0 / 108.0, -329.0 / 135.0, 7.0 / 3.0 },
        { 27931.0 / 240300.0, 0.0, 0.0, -631.0 / 16020.0, 2459.0 / 6675.0, -3572.0 / 12015.0, 5.0 / 267.0 },
        { 26114.0 / 12015.0, 0.0, 0.0, -7480.0 / 801.0, 67264.0 / 4005.0, -30640.0 / 2403.0, 1051.0 / 1335.0, 3.0 },
        { 33096587331.0 / 17382812500.0, 0.0, 0.0, -1828977848.0 / 173828125.0, 62801809904.0 / 4345703125.0, -9389764774.0 / 869140625.0, 6380757669.0 / 8691406250.0, 98417891.0 / 19531250.0, -1692691.0 / 39062500.0 },
        { -1456295425347.0 / 2642187500000.0, 0.0, 0.0, 110740056.0 / 34765625.0, -21221682384.0 / 4345703125.0, 58859060169.0 / 13906250000.0, -177381525069.0 / 1529687500000.0, -28942485159.0 / 27812500000.0, -1272297.0 / 312500000.0, 5151.0 / 297616.0 },
        { 844300798.0 / 137013275.0, 0.0, 0.0, -9997568.0 / 206035.0, 49636624.0 / 1030175.0, -3358834871.0 / 91067470.0, -40456983.0 / 1813108.0, 495817135.0 / 16647628.0, -149375.0 / 84266.0, 7470703125.0 / 1567431866.0, 1562500000.0 / 72342361.0 },
        { -26225423.0 / 37371100.0, 0.0, 0.0, 807744.0 / 98345.0, -205584.0 / 37825.0, 5882202.0 / 1278485.0, -84543.0 / 432718.0, -223415.0 / 39338.0, -3625.0 / 6188.0, 292968750.0 / 374084711.0, 0.0, 0.0 },
    };
    spec.tableau.b = { 4241.0 / 88200.0, 0.0, 0.0, 0.0, 0.0, 9946.0 / 23205.0, -10449.0 / 1925.0,
                       415449.0 / 1573075.0, -2025.0 / 5096.0, 48828125.0 / 44900856.0,
                       48828125.0 / 9843561.0, 463.0 / 12600.0, 0.0 };
    spec.tableau.b_hat = {
        3799.0 / 79800.0,
        0.0, 0.0, 0.0, 0.0,
        538.0 / 1365.0,
        351.0 / 1925.0,
        4149.0 / 15575.0,
        -45.0 / 392.0,
        48828125.0 / 284372088.0,
        0.0,
        0.0,
        221.0 / 4200.0,
    };
    spec.shape = EmbeddedShape::NoExtraStage;
    spec.adaptive = true;
    return spec;
}

/**
 * @brief Builds the `SSPRK3` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `SSPRK3`.
 */
SchemeSpec makeSSPRK3() {
    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 1.0, 1.0 / 2.0 };
    spec.tableau.a = { {}, {}, { 1.0 }, { 1.0 / 4.0, 1.0 / 4.0 } };
    spec.tableau.b = { 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0 };
    return spec;
}

/**
 * @brief Builds the `BoSha` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `BoSha`.
 */
SchemeSpec makeBogackiShampine() {
    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.embedded_order = 2;
    spec.tableau.c = { 0.0, 1.0 / 2.0, 3.0 / 4.0, 1.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 2.0 },
        { 0.0, 3.0 / 4.0 },
        { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0 },
    };
    spec.tableau.b = { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0 };
    spec.tableau.b_hat = { 7.0 / 24.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 8.0 };
    spec.shape = EmbeddedShape::ExtraStage;
    spec.adaptive = true;
    return spec;
}

/**
 * @brief Builds the `CashKarp` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `CashKarp`.
 */
SchemeSpec makeCashKarp() {
    SchemeSpec spec;
    spec.tableau.order = 5;
    spec.tableau.embedded_order = 4;
    spec.tableau.c = { 0.0, 1.0 / 5.0, 3.0 / 10.0, 3.0 / 5.0, 1.0, 7.0 / 8.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 5.0 },
        { 3.0 / 40.0, 9.0 / 40.0 },
        { 3.0 / 10.0, -9.0 / 10.0, 6.0 / 5.0 },
        { -11.0 / 54.0, 5.0 / 2.0, -70.0 / 27.0, 35.0 / 27.0 },
        { 1631.0 / 55296.0, 175.0 / 512.0, 575.0 / 13824.0, 44275.0 / 110592.0, 253.0 / 4096.0 },
    };
    spec.tableau.b = { 37.0 / 378.0, 0.0, 250.0 / 621.0, 125.0 / 594.0, 0.0, 512.0 / 1771.0 };
    spec.tableau.b_hat = { 2825.0 / 27648.0, 0.0, 18575.0 / 48384.0, 13525.0 / 55296.0,
                           277.0 / 14336.0, 1.0 / 4.0 };
    spec.shape = EmbeddedShape::NoExtraStage;
    spec.adaptive = true;
    return spec;
}

/**
 * @brief Builds the `DP45` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `DP45`.
 */
SchemeSpec makeDormandPrince45() {
    SchemeSpec spec;
    spec.tableau.order = 5;
    spec.tableau.embedded_order = 4;
    spec.tableau.c = { 0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 5.0 },
        { 3.0 / 40.0, 9.0 / 40.0 },
        { 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0 },
        { 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0 },
        { 9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0 },
        { 35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0 },
    };
    spec.tableau.b = { 35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0 };
    spec.tableau.b_hat = { 5179.0 / 57600.0, 0.0, 7571.0 / 16695.0, 393.0 / 640.0,
                           -92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0 };
    spec.shape = EmbeddedShape::ExtraStage;
    spec.adaptive = true;
    return spec;
}

/**
 * @brief Builds the `DP85` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `DP85`.
 */
SchemeSpec makeDormandPrince85() {
    SchemeSpec spec;
    spec.tableau.order = 8;
    spec.tableau.embedded_order = 5;
    spec.tableau.c = { 0.0, 0.05260015196, 0.07890022794, 0.1183503419, 0.2816496581,
                       0.3333333333, 0.25, 0.3076923077, 0.6512820513, 0.6,
                       0.8571428571, 1.0 };
    spec.tableau.a = {
        {},
        {},
        { 5.260015195876773e-2 },
        { 1.9725056984537899e-2, 5.9175170953613698e-2 },
        { 2.9587585476806849e-2, 0.0, 8.8762756430420548e-2 },
        { 2.4136513415926669e-1, 0.0, -8.8454947932828610e-1, 9.2483400326179200e-1 },
        { 3.7037037037037037e-2, 0.0, 0.0, 1.7082860872947387e-1, 1.2546768756682243e-1 },
        { 3.7109375e-2, 0.0, 0.0, 1.7025221101954404e-1, 6.0216538980455961e-2, -1.7578125e-2 },
        { 3.7092000118504793e-2, 0.0, 0.0, 1.7038392571223999e-1, 1.0726203044637328e-1, -1.5319437748624402e-2, 8.2737891638140229e-3 },
        { 6.2411095871607572e-1, 0.0, 0.0, -3.3608926294469413e+0, -8.6821934684172601e-1, 2.7592099699446708e+1, 2.0154067550477893e+1, -4.3489884181069959e+1 },
        { 4.7766253643826437e-1, 0.0, 0.0, -2.4881146199716676e+0, -5.9029082683684300e-1, 2.1230051448181194e+1, 1.5279233632882424e+1, -3.3288210968984863e+1, -2.0331201708508626e-2 },
        { -9.3714243008598733e-1, 0.0, 0.0, 5.1863724288440637e+0, 1.0914373489967296e+0, -8.1497870107469261e+0, -1.8520065659996960e+1, 2.2739487099350504e+1, 2.4936055526796524e+0, -3.0467644718982195e+0 },
        { 2.2733101475165382e+0, 0.0, 0.0, -1.0534495466737250e+1, -2.0008720582248625e+0, -1.7958931863118799e+1, 2.7948884529419960e+1, -2.8589982771350237e+0, -8.8728569335306295e+0, 1.2360567175794303e+1, 6.4339274601576353e-1 },
    };
    spec.tableau.b = { 5.4293734116568762e-2, 0.0, 0.0, 0.0, 0.0, 4.4503128927524089e+0,
                       1.8915178993145004e+0, -5.8012039600105848e+0, 3.1116436695781989e-1,
                       -1.5216094966251608e-1, 2.0136540080403035e-1, 4.4710615727772591e-2 };
    spec.tableau.b_hat = { 4.1173689122373888e-2, 0.0, 0.0, 0.0, 0.0, 5.6754693391286133e+0,
                           2.3872768489717506e+0, -7.4655811424655713e+0, 6.6149321570779360e-1,
                           -4.8634006837553356e-1, 1.1944219431891464e-1, 6.7065923591658886e-2 };
    spec.shape = EmbeddedShape::NoExtraStage;
    spec.adaptive = true;
    return spec;
}

/**
 * @brief Builds the `MP` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `MP`.
 */
SchemeSpec makeMidPoint() {
    SchemeSpec spec;
    spec.tableau.order = 2;
    spec.tableau.c = { 0.0, 0.5 };
    spec.tableau.a = { {}, {}, { 0.5 } };
    spec.tableau.b = { 0.0, 1.0 };
    return spec;
}

/**
 * @brief Builds the `Fehlberg2` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Fehlberg2`.
 */
SchemeSpec makeFehlberg2() {
    SchemeSpec spec;
    spec.tableau.order = 2;
    spec.tableau.embedded_order = 1;
    spec.tableau.c = { 0.0, 1.0 / 2.0, 1.0 };
    spec.tableau.a = { {}, {}, { 1.0 / 2.0 }, { 1.0 / 256.0, 255.0 / 256.0 } };
    spec.tableau.b = { 1.0 / 512.0, 255.0 / 256.0, 1.0 / 512.0 };
    spec.tableau.b_hat = { 1.0 / 256.0, 255.0 / 256.0, 0.0 };
    spec.shape = EmbeddedShape::NoExtraStage;
    spec.adaptive = true;
    return spec;
}

/**
 * @brief Builds the `Fehlberg5` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Fehlberg5`.
 */
SchemeSpec makeFehlberg5() {
    SchemeSpec spec;
    spec.tableau.order = 5;
    spec.tableau.embedded_order = 4;
    spec.tableau.c = { 0.0, 1.0 / 4.0, 3.0 / 8.0, 12.0 / 13.0, 1.0, 1.0 / 2.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 4.0 },
        { 3.0 / 32.0, 9.0 / 32.0 },
        { 1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0 },
        { 439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0 },
        { -8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0 },
    };
    spec.tableau.b = { 16.0 / 135.0, 0.0, 6656.0 / 12825.0, 28561.0 / 56430.0, -9.0 / 50.0, 2.0 / 55.0 };
    spec.tableau.b_hat = { 25.0 / 216.0, 0.0, 1408.0 / 2565.0, 2197.0 / 4104.0, -1.0 / 5.0, 0.0 };
    spec.shape = EmbeddedShape::NoExtraStage;
    spec.adaptive = true;
    return spec;
}

/**
 * @brief Builds the `Heun2` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Heun2`.
 */
SchemeSpec makeHeun2() {
    SchemeSpec spec;
    spec.tableau.order = 2;
    spec.tableau.c = { 0.0, 1.0 };
    spec.tableau.a = { {}, {}, { 1.0 } };
    spec.tableau.b = { 0.5, 0.5 };
    return spec;
}

/**
 * @brief Builds the `Heun3` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Heun3`.
 */
SchemeSpec makeHeun3() {
    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 1.0 / 3.0, 2.0 / 3.0 };
    spec.tableau.a = { {}, {}, { 1.0 / 3.0 }, { 0.0, 2.0 / 3.0 } };
    spec.tableau.b = { 1.0 / 4.0, 0.0, 3.0 / 4.0 };
    return spec;
}

/**
 * @brief Builds the `HW` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `HW`.
 */
SchemeSpec makeHouwenWray() {
    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 8.0 / 15.0, 2.0 / 3.0 };
    spec.tableau.a = { {}, {}, { 8.0 / 15.0 }, { 1.0 / 4.0, 5.0 / 12.0 } };
    spec.tableau.b = { 1.0 / 4.0, 0.0, 3.0 / 4.0 };
    return spec;
}

/**
 * @brief Builds the `Newton` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Newton`.
 */
SchemeSpec makeNewton() {
    SchemeSpec spec;
    spec.tableau.order = 1;
    spec.tableau.c = { 0.0 };
    spec.tableau.a = { {}, {} };
    spec.tableau.b = { 1.0 };
    return spec;
}

/**
 * @brief Builds the `Nystroem` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Nystroem`.
 */
SchemeSpec makeNystroem() {
    SchemeSpec spec;
    spec.tableau.order = 5;
    spec.tableau.c = { 0.0, 1.0 / 3.0, 2.0 / 5.0, 1.0, 2.0 / 3.0, 4.0 / 5.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 3.0 },
        { 4.0 / 25.0, 6.0 / 25.0 },
        { 1.0 / 4.0, -3.0, 15.0 / 4.0 },
        { 2.0 / 27.0, 10.0 / 9.0, -50.0 / 81.0, 8.0 / 81.0 },
        { 2.0 / 25.0, 12.0 / 25.0, 2.0 / 15.0, 8.0 / 75.0, 0.0 },
    };
    spec.tableau.b = { 23.0 / 192.0, 0.0, 125.0 / 192.0, 0.0, -27.0 / 64.0, 125.0 / 192.0 };
    return spec;
}

/**
 * @brief Builds the `Ralston` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Ralston`.
 */
SchemeSpec makeRalston() {
    SchemeSpec spec;
    spec.tableau.order = 2;
    spec.tableau.c = { 0.0, 2.0 / 3.0 };
    spec.tableau.a = { {}, {}, { 2.0 / 3.0 } };
    spec.tableau.b = { 1.0 / 4.0, 3.0 / 4.0 };
    return spec;
}

/**
 * @brief Builds the `Ralston3` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Ralston3`.
 */
SchemeSpec makeRalston3() {
    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 1.0 / 2.0, 3.0 / 4.0 };
    spec.tableau.a = { {}, {}, { 1.0 / 2.0 }, { 0.0, 3.0 / 4.0 } };
    spec.tableau.b = { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0 };
    return spec;
}

/**
 * @brief Builds the `Ralston4` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Ralston4`.
 */
SchemeSpec makeRalston4() {
    SchemeSpec spec;
    spec.tableau.order = 4;
    spec.tableau.c = { 0.0, 0.4, 0.45573725421, 1.0 };
    spec.tableau.a = {
        {},
        {},
        { 0.4 },
        { 0.29697760924, 0.15875964497 },
        { 0.21810038822, -3.05096514869, 3.83286476047 },
    };
    spec.tableau.b = { 0.17476028226, -0.55148066287, 1.2055355994, 0.17118478122 };
    return spec;
}

/**
 * @brief Builds the `Rule38` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `Rule38`.
 */
SchemeSpec makeRule38() {
    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 };
    spec.tableau.a = { {}, {}, { 1.0 / 3.0 }, { -1.0 / 3.0, 1.0 }, { 1.0, -1.0, 1.0 } };
    spec.tableau.b = { 1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0 };
    return spec;
}

/**
 * @brief Builds the `RK3` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `RK3`.
 */
SchemeSpec makeRungeKutta3() {
    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 0.5, 1.0 };
    spec.tableau.a = { {}, {}, { 0.5 }, { -1.0, 2.0 } };
    spec.tableau.b = { 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0 };
    return spec;
}

/**
 * @brief Builds the `RK4` scheme spec.
 * @return [SchemeSpec] The tableau and stage-plan description of `RK4`.
 */
SchemeSpec makeRungeKutta4() {
    SchemeSpec spec;
    spec.tableau.order = 4;
    spec.tableau.c = { 0.0, 0.5, 0.5, 1.0 };
    spec.tableau.a = { {}, {}, { 0.5 }, { 0.0, 0.5 }, { 0.0, 0.0, 1.0 } };
    spec.tableau.b = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    return spec;
}

/**
 * @brief The registered schemes keyed by solver name, built once.
 * @return [const std::map<std::string, SchemeSpec>&] Every scheme spec.
 */
const std::map<std::string, SchemeSpec>& catalog() {
    static const std::map<std::string, SchemeSpec> specs = {
        { "NSRK78", makeNSRK78() },
        { "SSPRK3", makeSSPRK3() },
        { "BoSha", makeBogackiShampine() },
        { "CashKarp", makeCashKarp() },
        { "DP45", makeDormandPrince45() },
        { "DP85", makeDormandPrince85() },
        { "MP", makeMidPoint() },
        { "Fehlberg2", makeFehlberg2() },
        { "Fehlberg5", makeFehlberg5() },
        { "Heun2", makeHeun2() },
        { "Heun3", makeHeun3() },
        { "HW", makeHouwenWray() },
        { "Newton", makeNewton() },
        { "Nystroem", makeNystroem() },
        { "Ralston", makeRalston() },
        { "Ralston3", makeRalston3() },
        { "Ralston4", makeRalston4() },
        { "Rule38", makeRule38() },
        { "RK3", makeRungeKutta3() },
        { "RK4", makeRungeKutta4() },
    };
    return specs;
}

}

const SchemeSpec& schemeSpec( const std::string& key ) {
    const auto it = catalog().find( key );
    if ( it == catalog().end() ) throw std::out_of_range( "schemeSpec: unknown scheme '" + key + "'" );
    return it->second;
}

std::vector<std::string> schemeKeys() {
    std::vector<std::string> keys;
    for ( const auto& entry : catalog() ) keys.push_back( entry.first );
    return keys;
}

}
