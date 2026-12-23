"""Known devices with the values of their data sheets.

Only values that the simulation uses are listed. ``note`` says what is taken from the source and what
is not in it. Prices, availability and connector versions are left out on purpose.
"""

from __future__ import annotations

from typing import Any, NamedTuple

__all__ = ["DEVICES", "GENERIC", "Device", "devices_for"]

GENERIC = "Typical values"
"""Maker of the entries that belong to no product."""


class Device(NamedTuple):
    """A known device."""

    name: str
    maker: str
    kind: str
    values: dict[str, Any]
    """Values set by choosing it; all others stay as they are."""
    note: str = ""
    link: str = ""
    """Page with the data."""

    @property
    def short(self) -> str:
        """Name without the maker."""
        return self.name.removeprefix(self.maker).strip()


_GO = "https://www.gophotonics.com/products/"
_THOR_2X2 = "https://thorlabs.com/newgrouppage9.cfm?objectgroup_id=9152"
_AGILTRON = "https://agiltron.com/dlc/specs/1x2%202x2%20SM%20Standard%20fiber%20optic%20coupler.pdf"
_UPD = (
    "https://www.alphalas.com/images/stories/products/laser_diagnostic_tools/"
    "Ultrafast_Photodetectors_UPD_ALPHALAS.pdf"
)
_SMF = (
    "https://csmedia.corning.com/media/worldwide/coc/documents/Fiber/"
    "product-information-sheets/PI-1424-AEN.pdf"
)
_LIMIT = "Excess loss: the limit from the list (below 0.15 dB), a real coupler can be better."
_ONE_TWO = "Taken from the 1×2 version {}, connectors not included."
_NARROW = "The line is narrower than the smallest line width of the simulation (0.01 nm)."
_PULSED = "Here the function generator switches the light on and off without loss."
_SMF_VALUES = {
    "glass": "own",
    "attenuation_db_km": 0.18,
    "dispersion": 18.0,
    "slope": 0.059,
    "n_g": 1.4682,
}
_SMF_NOTE = (
    "Attenuation and dispersion are the upper limits of the data sheet at 1550 nm. The slope is "
    "calculated from the limit at the zero dispersion wavelength."
)


def _thor_coupler(name: str, ratio: float, source: str, link: str) -> Device:
    note = f"{_LIMIT} {_ONE_TWO.format(source)}"
    return Device(name, "Thorlabs", "coupler", {"ratio": ratio, "loss_db": 0.15}, note, link)


_ALL = (
    Device(
        "Thorlabs BOA1550S",
        "Thorlabs",
        "boa",
        {
            "gain_db": 27.0,
            "psat_dbm": 18.0,
            "p10_dbm": 21.0,
            "noise_figure_db": 8.5,
            "gain_width_nm": 105.0,
        },
        "Typical values at 900 mA. Gain at lower currents is an estimate from the ASE curve.",
        _GO + "fiber-optic-amplifiers/thorlabs-inc/13-46-boa1550s",
    ),
    Device(
        "Thorlabs BOA1004P",
        "Thorlabs",
        "boa",
        {
            "gain_db": 27.0,
            "psat_dbm": 15.0,
            "p10_dbm": 18.0,
            "noise_figure_db": 7.5,
            "gain_width_nm": 85.0,
        },
        "Typical values at 600 mA. The output at -10 dB gain (3 dB more) and the change with the "
        "current are taken over from the BOA1550S, they are not in the list.",
        _GO + "fiber-optic-amplifiers/thorlabs-inc/13-46-boa1004p",
    ),
    Device(
        "Thorlabs SFL1550S",
        "Thorlabs",
        "source",
        {"wavelength_nm": 1550.0, "power_mw": 40.0, "width_nm": 0.01},
        f"External cavity laser, 40 mW, 50 kHz typical. {_NARROW} {_PULSED}",
        _GO + "laser-diodes/thorlabs-inc/30-46-sfl1550s",
    ),
    Device(
        "Thorlabs DFB1550LP",
        "Thorlabs",
        "source",
        {"wavelength_nm": 1550.0, "power_mw": 20.0, "width_nm": 0.01},
        f"DFB laser, at least 20 mW, 2 MHz typical. {_NARROW} {_PULSED}",
        "https://macrogroup.ru/upload/iblock/ba0/m061uo7nn3iu1xcpx074f03632h2vfup/"
        "DFB1550LP_SpecSheet.pdf",
    ),
    Device(
        "Newport LDB-DFB-1550-20",
        "Newport",
        "source",
        {"wavelength_nm": 1550.0, "power_mw": 20.0, "width_nm": 0.01},
        f"DFB laser, 20 mW, at most 3 MHz. {_NARROW} {_PULSED}",
        "https://www.newport.com/p/LDB-DFB-1550-20",
    ),
    Device(
        "Santec TSL-570 (1500-1630 nm)",
        "Santec",
        "source",
        {"power_mw": 10.0, "width_nm": 0.01},
        f"Tunable laser, set the wavelength yourself. More than 10 dBm at the peak. {_NARROW} "
        f"{_PULSED}",
        "https://www.santec.com/dcms_media/other/instruments_TSL-570-C-E.pdf",
    ),
    *(
        Device("Corning SMF-28 Ultra", "Corning", kind, _SMF_VALUES, _SMF_NOTE, _SMF)
        for kind in ("fiber", "spool", "pc")
    ),
    Device(
        "Open flat fiber end (3.4 %)",
        GENERIC,
        "loss",
        {"loss_db": 0.15, "return_db": 14.7},
        "Reflection between glass and air.",
    ),
    Device(
        "FC/PC connector",
        GENERIC,
        "loss",
        {"loss_db": 0.3, "return_db": 45.0},
        "Typical values, not of one product.",
    ),
    Device(
        "FC/APC connector",
        GENERIC,
        "loss",
        {"loss_db": 0.3, "return_db": 60.0},
        "Typical values, not of one product.",
    ),
    Device(
        "Thorlabs fiber retroreflector",
        "Thorlabs",
        "mirror",
        {},
        "Only the name: type the reflectivity of your data sheet.",
    ),
    _thor_coupler(
        "Thorlabs TW1550R5A2 (50:50)",
        50.0,
        "TW1550R5A1",
        "https://www.thorlabs.com/thorproduct.cfm?partnumber=TW1550R5A2",
    ),
    _thor_coupler("Thorlabs 1550 nm 2×2 (75:25)", 75.0, "TN1550R3A1", _THOR_2X2),
    _thor_coupler("Thorlabs 1550 nm 2×2 (90:10)", 90.0, "TN1550R2F1", _THOR_2X2),
    _thor_coupler("Thorlabs 1550 nm 2×2 (99:1)", 99.0, "TW1550R1F1", _THOR_2X2),
    Device(
        "Thorlabs BXC15 (50:50)",
        "Thorlabs",
        "coupler",
        {"ratio": 50.0},
        "Benchtop coupler for 1550 ± 100 nm, from the label of the device. No data sheet was found: "
        "the loss stays as it is, type your own.",
    ),
    Device(
        "Newport F-CPL-S22155 (50:50)",
        "Newport",
        "coupler",
        {"ratio": 50.0, "loss_db": 0.06},
        "Typical excess loss. Return loss 55 dB in the list, not set here.",
        "https://np.s2.mks.com/p/F-CPL-S22155",
    ),
    Device(
        "Newport F-CPL-S22151 (90:10)",
        "Newport",
        "coupler",
        {"ratio": 90.0, "loss_db": 0.06},
        "Typical excess loss. Return loss 55 dB in the list, not set here. No longer sold.",
        "https://www.newport.com/p/F-CPL-S22151",
    ),
    *(
        Device(
            f"Agiltron standard 2×2 ({ratio:g}:{100 - ratio:g})",
            "Agiltron",
            "coupler",
            {"ratio": ratio, "loss_db": 0.1},
            "Excess loss of grade A without connectors.",
            _AGILTRON,
        )
        for ratio in (50.0, 90.0, 99.0)
    ),
    Device(
        "Thorlabs 6015-3",
        "Thorlabs",
        "circulator",
        {"loss_db": 0.8},
        "1525 to 1610 nm, 0.8 to 1 dB, isolation above 40 dB (perfect in the simulation).",
        _GO + "fiber-optic-circulators/thorlabs-inc/15-46-6015-3-fc",
    ),
    Device(
        "Newport F-CIR-15-P",
        "Newport",
        "circulator",
        {"loss_db": 0.6},
        "Typical loss, isolation 50 dB (perfect in the simulation). No longer sold.",
        "https://www.newport.com/p/F-CIR-15-P-FA",
    ),
    Device(
        "FS 3-port circulator, 1550 nm",
        "FS",
        "circulator",
        {"loss_db": 0.8},
        "Largest loss of the data sheet, isolation at least 40 dB (perfect in the simulation).",
        "https://img-en.fs.com/file/datasheet/"
        "3-ports-polarization-insensitive-optical-circulator-datasheet.pdf",
    ),
    Device(
        "Alnair Labs CVF-300CL",
        "Alnair Labs",
        "filter",
        {"width_nm": 0.03, "shape": "flat"},
        "Tunable filter, 1525 to 1610 nm, with adjustable bandwidth from 0.03 nm (set here), edges "
        "steeper than 1000 dB/nm (vertical in the simulation), 50 dB suppression. The source gives no "
        "loss: type your own.",
        "https://laserfocusworld.com/optics/article/16558292/"
        "alnair-labs-variable-filter-is-tunable-from-1525-to-1610-nm",
    ),
    Device(
        "Thorlabs IO-H-1550",
        "Thorlabs",
        "isolator",
        {"loss_db": 0.5, "isolation_db": 30.0},
        "The list gives the loss as 0.5 dB without saying if it is typical or a limit.",
        _GO + "fiber-optic-isolators/thorlabs-inc/17-46-io-h-1550apc",
    ),
    *(
        Device(
            f"Alphalas {name}",
            "Alphalas",
            "photodiode",
            {"bandwidth_mhz": mhz},
            "Lower limit of the photodiode alone; a slower oscilloscope limits the signal more.",
            _UPD,
        )
        for name, mhz in (
            ("UPD-15-IR2-FC", 25000.0),
            ("UPD-35-IR2-FC", 10000.0),
            ("UPD-70-IR2-FC", 5000.0),
        )
    ),
    Device(
        "Thorlabs DET08CFC",
        "Thorlabs",
        "photodiode",
        {"bandwidth_mhz": 5000.0},
        "Photodiode alone at 12 V bias and 50 Ω; a slower oscilloscope limits the signal more.",
        "https://emin.com.mm/thorlabsdet08cfc-thorlabs-det08cfc-high-speed-fiber-coupled-detectors-"
        "5-ghz-800-1700-nm-8-32-tap-132658/pr.html",
    ),
    Device(
        "Anritsu MS9740A",
        "Anritsu",
        "osa",
        {"rbw_nm": 0.03},
        "Smallest setting; also 0.05, 0.07, 0.1, 0.2, 0.5 and 1 nm.",
        "https://teams.femto-st.fr/FRI-LIGHT/sites/femto-st.fr.FRI-LIGHT/files/content/images/"
        "osa-_ms9740a.pdf",
    ),
    Device(
        "Anritsu MS9740B",
        "Anritsu",
        "osa",
        {"rbw_nm": 0.03},
        "Smallest setting; also 0.05, 0.07, 0.1, 0.2, 0.5 and 1 nm.",
        "https://dl.cdn-anritsu.com/en-en/test-measurement/files/Brochures-Datasheets-Catalogs/"
        "Brochure/ms9740b-e1600.pdf",
    ),
    Device(
        "Yokogawa AQ6370D",
        "Yokogawa",
        "osa",
        {"rbw_nm": 0.02},
        "Smallest setting; also 0.05, 0.1, 0.2, 0.5, 1 and 2 nm.",
        "https://www.electrorent.com/de/products/network-and-fiber-installations/"
        "optical-spectrum-analyzers/yokogawa/aq6370d/01t1O000004TmVhQAK",
    ),
)

DEVICES: dict[tuple[str, str], Device] = {(d.kind, d.name): d for d in _ALL}
"""All known devices: type of the part and name → device."""


def devices_for(kind: str) -> list[Device]:
    """Devices of one type, sorted by maker; typical values come first."""
    found = [d for d in _ALL if d.kind == kind]
    return sorted(found, key=lambda d: (d.maker != GENERIC, d.maker))
