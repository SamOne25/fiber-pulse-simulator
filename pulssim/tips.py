"""Tooltip texts of the window."""

from __future__ import annotations

from typing import NamedTuple


class Tip(NamedTuple):
    """Short text and explanation of one tooltip."""

    short: str
    extended: str = ""


TIPS: dict[str, Tip] = {
    "kit_template": Tip(
        "Replace the bench by a ready setup",
        "Start values can be changed in local_setup.json. Undo brings the old bench back.",
    ),
    "kit_open": Tip("Open a setup from a file"),
    "kit_save": Tip(
        "Save this setup to a file",
        "Files in the folder my_setups appear in the list of templates. The last setup is also kept "
        "without saving.",
    ),
    "kit_undo": Tip("Take back the last change (Ctrl+Z)"),
    "kit_shot": Tip(
        "Drive pulse that is shown",
        "The simulation starts from noise at pulse 1. The last one shows the steady state, if "
        "there are enough round trips.",
    ),
    "kit_fit": Tip(
        "Show the whole setup",
        "Mouse wheel = zoom, drag the background = move, Shift and drag = select several parts",
    ),
    "kit_follow": Tip(
        "Pulse shown enlarged",
        "A pulse is a few metres long. In a long fiber the plot shows 12 m on both sides of it.",
    ),
    "kit_track": Tip(
        "Follow one or several wavelengths through the setup",
        "Tick the wavelengths and press Play: a dot runs along the way of this wavelength with the same speed everywhere on "
        "the screen, so time runs slowly in the short parts and fast in the long fiber. The other "
        "wavelengths are pale. The way is the one with the lowest loss. The time at the dot counts "
        "from the drive pulse (half of its rising edge) to the marked place of the pulse.",
    ),
    "kit_track_to": Tip(
        "Where the followed light goes",
        "Once round the loop, or from the BOA to a photodiode or OSA.",
    ),
    "kit_track_mark": Tip(
        "Place of the dot in the pulse",
        "Start and end are the places where the power is half of the peak. The broad band is the "
        "real length of the pulse between them, about 0.2 m per ns. In a long fiber it is too short "
        "to be seen.",
    ),
    "kit_track_side": Tip(
        "Light that leaves the followed way",
        "Small dots run along every other exit of couplers, gratings and reflecting parts until "
        "their peak power falls below this limit. The number is the loss since the last BOA. "
        "Connectors reflect only if you give them a return loss (typical: 45 to 60 dB).",
    ),
    "kit_resonances": Tip(
        "Set the frequency to the resonance of a grating",
        "The frequencies are calculated from the round trip times of this setup and follow every "
        "change of it. Any other frequency: type it at Value.",
    ),
    "scope_scale": Tip(
        "Time per division",
        "The mouse wheel over the plot zooms too, and dragging moves the time.",
    ),
    "scope_shift": Tip("Move the window by one division"),
    "scope_jump": Tip("Move the window to the first strong pulse of this channel"),
    "scope_layout": Tip(
        "Height of the channels",
        "On top of or below each other: every channel is drawn to its full height, the legend has "
        "the values. True power: all photodiodes with the same scale in mW.",
    ),
    "scope_light": Tip("Show only one wavelength. A real photodiode sees all the light."),
    "scope_align": Tip(
        "All pulses start at 0",
        "Every channel is moved by the time at which its strongest pulse reaches half of its "
        "height. The legend has this time.",
    ),
    "scope_channel": Tip("Switch this channel on or off; its colour is the one of the cable"),
    "scope_live": Tip(
        "Draw the signals only up to the moment of the animation, as the light and the "
        "cables bring them; off = the whole signals are always visible"
    ),
    "scope_beside": Tip("Show the spectrum of an OSA beside the signals"),
    "osa_side": Tip(
        "What the OSA shows",
        "The light of this moment, or the average over many pulses as on a real OSA. The same "
        "choice is in the menu of the right mouse button at the OSA.",
    ),
    "power_table": Tip(
        "Pulse at every connection",
        "Peak and duration belong to the strongest pulse; energy and mean power count all light of one "
        "drive period.",
    ),
    "kit_magnify": Tip(
        "Show the part under the mouse in large",
        "Works for OSAs, photodiodes, fibers, gratings, mirrors and the oscilloscope. The picture keeps "
        "running with Play.",
    ),
    "help": Tip("Guide through the window and more"),
    "kit_every": Tip(
        "Show all pulses that are on the way at the same time, with all their reflections",
        "With a harmonic there are several of them. An orange ring marks places where light from the "
        "side runs together with a stronger pulse. Their powers add up: the model has no optical "
        "phase, so it cannot show interference. Connectors reflect only with a return loss.",
    ),
    "kit_shown": Tip(
        "Number at the followed pulse",
        "Time since the drive pulse, or the distance travelled in the fibers since the BOA.",
    ),
    "kit_reflections": Tip(
        "All light that leaves the way of the followed wavelength",
        "Two pulses that run in the same direction keep their distance. The table shows how far this "
        "light is from the nearest main pulse there. A double click shows the moment.",
    ),
    "window_on": Tip(
        "Look at a short piece of the time in slow motion, forwards and backwards",
        "Choose where it begins and how long it is. Everything on the bench shows this time.",
    ),
    "window_start": Tip(
        "Event at which the window begins",
        "It begins a little earlier, so that the front of the light is seen coming.",
    ),
    "window_visit": Tip("Light passes this part several times per period: which time"),
    "window_length": Tip("Length of the window"),
    "window_play": Tip("Play the window in this direction, at the speed chosen beside Play"),
    "window_slider": Tip("Place in the window; the arrow keys move it in small steps"),
    "kit_pd_layers": Tip(
        "Lines, or coloured layers on top of each other",
        "Every layer is as high as the power of this wavelength; other light is mostly ASE. The "
        "percentages are shares of the energy. Lasing = at least ten times the energy of the first "
        "drive pulse, which is pure ASE.",
    ),
    "osa_snapshot": Tip(
        "Keep the averaged spectrum as a curve",
        "It stays after a new simulation and after closing the program.",
    ),
    "osa_snapshots": Tip(
        "Stored spectra",
        "The tick shows or hides a curve, a double click changes its name.",
    ),
    "scan_hover": Tip(
        "The line follows the mouse over the first two plots",
        "A click into a plot keeps the frequency, another click lets the line go again.",
    ),
    "kit_focus": Tip(
        "Look at one part only",
        "Play then runs fast through the rest of every period. Also with Until steady: every pulse "
        "is shown at this part until the light is steady. A right click on a part does the same.",
    ),
    "kit_focus_mode": Tip(
        "At the chosen part",
        "Slow: the light passes at the speed chosen beside Play. Pause: it stops at the moment with "
        "the most light, Play goes on to the next one.",
    ),
    "scope_cursors": Tip("Two lines to drag; the time between them is shown on the right"),
    "kit_osa_go": Tip("Show the moment when the most light arrives at this OSA"),
    "kit_pd_go": Tip("Show the moment when the most light arrives at this photodiode"),
    "kit_otdr": Tip(
        "Take length, attenuation and joints from an OTDR measurement",
        "Reads .sor files and text files (.csv, .txt) with distance and level. The travel time is "
        "kept, so the resonance fits the measured line.",
    ),
    "kit_loops": Tip(
        "Closed ways through a BOA",
        "Frequency at which one pulse is in the loop. Linear lasers pass the BOA twice per round "
        "trip, rings once. The gain is not part of the loss.",
    ),
    "mirror_fiber_m": Tip("Fiber between the mirror and its connector"),
    "boa_left_m": Tip("Fiber between the mirror-side connector and the BOA"),
    "boa_right_m": Tip("Fiber between the BOA and the polarization controller"),
    "pc_m": Tip(
        "Fiber length of the polarization controller",
        "It only shifts all resonances "
        "together (1 m of 50 km: about 0.04 Hz at 2 kHz) and does not change the pulse shapes.",
    ),
    "line_km": Tip(
        "Length of the long fiber used for the calculation (all parts together)",
        "Change the value freely for any other length; the button Custom is then active.",
    ),
    "coax_m": Tip(
        "Coaxial cable between photodiode and scope (delays the scope trace)",
        "Assumed signal velocity: 0.66 c, about 5 ns per metre.",
    ),
    "end": Tip(
        "What reflects the light at the end of the long fiber",
        "Array: gratings one after another. Single FBG: one grating. Mirror: every wavelength "
        "comes back from the same place, so the laser chooses its wavelength by the drive "
        "frequency; the wavelengths in the table are then only the ones that are followed.",
    ),
    "spacing_cm": Tip("Distance between two gratings"),
    "gain_offset_db": Tip(
        "Unknown value: correction of the gain estimated from the data sheet",
        "The data sheet gives the gain at 900 mA. The gain at another current is an estimate from the "
        "ASE curve; 0 dB = this estimate. Fit the value to the measured ASE of your own BOA.",
    ),
    "sat_offset_db": Tip(
        "Unknown value: correction of the estimated saturation power",
        "0 dB = estimate from the data sheet. The real value at a pulse current can be several dB "
        "lower; fit it to a measurement of your own BOA.",
    ),
    "carrier_ns": Tip(
        "Unknown value: carrier lifetime of the BOA (0 = the gain follows instantly)",
        "Values above 0 calculate the gain step by step, which takes several times longer.",
    ),
    "pulse_ns": Tip(
        "Width of the drive pulse (between the 50 % points of its edges)",
        "The light has to pass the BOA twice per round trip, before and after the mirror. "
        "Laser operation needs a gate longer than the way BOA - mirror - BOA (about 10 ns "
        "per metre of fiber).",
    ),
    "rise_ns": Tip(
        "Rise time of the driver voltage (10-90 %)",
        "A driver behind the function generator changes the "
        "shape; load the recorded driver pulse to use the real one. The gain follows the current "
        "along the curve estimated from the ASE curve of the BOA1550S data sheet, so the light "
        "rises faster than the current.",
    ),
    "fall_ns": Tip("Fall time of the driver voltage (90-10 %)"),
    "gain_db": Tip(
        "Small-signal gain of the BOA at the gain centre",
        "Default: data sheet Thorlabs BOA1550S, typical 27 dB (min. 24 dB) at 900 mA, continuous "
        "operation. A lower pulse current gives less gain.",
    ),
    "psat_dbm": Tip(
        "Output power at which the BOA gain has dropped by 3 dB",
        "Data sheet BOA1550S at 900 mA: typical 18 dBm (min. 17 dBm). At lower currents the "
        "program scales the power with (I − 50 mA), e.g. about −3 dB at 475 mA (estimate).",
    ),
    "p10_dbm": Tip(
        "Output power at which the BOA gain has dropped by 10 dB",
        "Read from the gain curve of the BOA1550S data sheet: about 21 dBm at 900 mA.",
    ),
    "gain_center_nm": Tip(
        "Wavelength of the highest gain",
        "Data sheet BOA1550S at 900 mA: about 1557 nm. It moves to longer wavelengths at less current.",
    ),
    "gain_width_nm": Tip(
        "3-dB bandwidth of the gain",
        "Data sheet BOA1550S at 900 mA: typical 105 nm. At less current it is narrower.",
    ),
    "noise_figure_db": Tip(
        "Noise figure of the BOA (BOA1550S: 8.5 dB); sets the ASE the laser starts from"
    ),
    "n_g": Tip("Group index of the fiber at 1550 nm"),
    "dispersion": Tip(
        "Chromatic dispersion D at 1550 nm (SMF-28: typically about 17, data sheet at most 18)",
        "Group delay against 1550 nm: L·(D·Δλ + S·Δλ²/2). Longer wavelengths are slower.",
    ),
    "slope": Tip("Dispersion slope S (standard single-mode fiber: about 0.058)"),
    "attenuation_db_km": Tip(
        "Fiber attenuation at 1550 nm (standard single-mode fiber: about 0.2 dB/km)",
        "The view 'Along the fiber' adds the change with the wavelength from textbook values "
        "for single-mode fiber: about 0.001 dB/km or less between 1540 and 1560 nm.",
    ),
    "splice_db": Tip("Loss between two parts of the long fiber per pass"),
    "harmonic": Tip("Harmonic N of the drive frequency (number of pulses in the setup)"),
    "resonant_nm": Tip(
        "The drive frequency fits the round trip of this grating",
        "Only this wavelength meets the open BOA again after every round trip and grows. The "
        "others come back a few ns too early or too late, so they stay weak (noise).",
    ),
    "detune_ns": Tip(
        "Offset Δt per round trip from the resonance (positive = higher frequency)",
        "f = N / (T − Δt). It is the x axis of the frequency scan: set the Δt of another grating "
        "to see that wavelength lase.",
    ),
    "play": Tip("Play: BOA and mirror arm, way to the array, reflection, way back"),
    "kit_speed": Tip(
        "Speed of the animation",
        "Below 1× = slow motion. A right click on a fiber sets an extra speed for this fiber. Pulse by pulse stays at the same moment and jumps from drive pulse "
        "to drive pulse, so you see the build-up quickly.",
    ),
    "kit_steady": Tip(
        "Run until the spectrum no longer changes",
        "Simulates as many round trips as needed (at most 500) and plays them pulse by pulse. Steady "
        "= from this pulse on all wavelengths stay within 2 % of the strongest one, and the other "
        "light within 2 %.",
    ),
    "restart": Tip(
        "Back to the first drive pulse",
        "Play then runs from pulse to pulse, so you see how the light builds up.",
    ),
    "kit_osa_floor": Tip(
        "Lowest level of the plots",
        "The simulated OSA has no noise of its own, so everything down to here is light. A real OSA "
        "ends earlier at its noise floor.",
    ),
    "kit_length": Tip(
        "Length of the whole line",
        "Type any length. With several reels all of them are made longer or shorter by the same factor.",
    ),
    "kit_ready": Tip("Take a line from the list with its length, reels and connectors"),
    "place_fiber": Tip("Fiber in which the OSA and the photodiode are held"),
    "place_way": Tip("Direction of the light that is shown"),
    "place_slider": Tip("Place in the fiber, counted from port a"),
    "place_table": Tip(
        "Pulses of all gratings at this place",
        "The distances come from the dispersion and from the places of the gratings.",
    ),
    "kit_load_pulse": Tip(
        "Take the pulse shape from a measurement",
        "Reads channel 2 of the array scope [sweep, sample, (time, CH1 ... CH4)] in an .npz file. The current at the BOA gets the "
        "same shape.",
    ),
    "kit_pd_count": Tip(
        "How many pulses are shown one after another",
        "It starts at the chosen drive pulse, or ends with the last one if there are not enough "
        "after it. The mouse wheel zooms, a right click on the plot shows everything again.",
    ),
    "kit_pd_gaps": Tip(
        "Leave out the dark time between the pulses",
        "The pulses are far shorter than the period. Without the tick the time is true to scale, "
        "as on a real oscilloscope, and every pulse is only a thin line until you zoom in.",
    ),
    "kit_pd_tabs": Tip("One tab for every photodiode on the bench"),
    "kit_osa_tabs": Tip("One tab for every OSA on the bench"),
    "kit_devices": Tip(
        "Order of the known devices",
        "Click a device to put it on the bench. Its values come from data sheets or product lists.",
    ),
    "kit_model": Tip(
        "Known devices of this type",
        "Choosing one sets its name and values, the length of a fiber stays. You can change every "
        "value afterwards. Own parts are listed too.",
    ),
    "kit_own_part": Tip(
        "Save this part with its values",
        "It then appears under My parts and can be added with one click. Stored on this computer "
        "only (my_parts.json). A right click on its button deletes it.",
    ),
    "kit_boa_times": Tip(
        "When the BOA reacts to the rising edge",
        "Calculated from the edge, the current and the values of this BOA.",
    ),
    "kit_reels": Tip(
        "Fiber from several reels, one after another",
        "Every row is a reel and can be edited; the last column is the loss of the connector behind it. Add reel puts "
        "a connector of 0.3 dB (assumed) in front of the new reel.",
    ),
    "scan_detector": Tip("Photodiode or OSA that is read"),
    "scan_auto": Tip(
        "Scan around the resonances of all gratings",
        "The range follows from the round trip times and the pulse width. Without the tick you can "
        "type your own range.",
    ),
    "scan_points": Tip("Number of frequencies"),
    "scan_rounds": Tip(
        "Round trips simulated at every frequency",
        "Close to the threshold the laser needs more round trips until it is steady.",
    ),
    "scan_go": Tip(
        "Simulate the setup at every frequency",
        "There is no waiting time of an OSA and no noise. The function generator on the bench keeps "
        "its frequency.",
    ),
    "scan_mirror": Tip(
        "Compare the scan with and without light thrown back at one part",
        "To find out whether a connector causes wrong lines in a measurement. The scan runs twice. "
        "Dashed = without the reflection, dotted lines = where each wavelength would be resonant "
        "over the reflection. The setup on the bench does not change.",
    ),
    "scan_share": Tip(
        "Share of the light that is thrown back",
        "Typical: angled connector (APC) 0.0001 %, polished connector (PC) 0.003 %, open flat fiber "
        "end or a gap 3.4 %. Dirty or damaged connectors are in between.",
    ),
    "scan_use": Tip("Set the function generator to the frequency of the orange line"),
    "slider": Tip(
        "Time after the BOA was switched on",
        "0.5-ns steps near the BOA and at the gratings; the ways through the long fiber are "
        "shown in a few big steps.",
    ),
    "jump": Tip("Jump to the moment the pulse centre of this wavelength is at its grating"),
    "log": Tip(
        "Height of the pulses: dBm scale (−50 to +25 dBm) or linear",
        "Linear: relative to the strongest wavelength at this place.",
    ),
    "scan": Tip(
        "Simulate a frequency scan ±30 ns around the resonance (some seconds)",
        "Runs the same model for 121 drive frequencies (61 with a mirror, about half a minute) and shows the pulse energy of every "
        "wavelength after the last round trip.",
    ),
}
