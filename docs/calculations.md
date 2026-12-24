# How it is calculated

Power envelopes P(t) per grating wavelength plus one channel for the remaining ASE.

- **Delay** BOA → z: (z − z_BOA)·n_g/c₀ + L_line(z)·(D·Δλ + S·Δλ²/2), Δλ = λ − 1550 nm.
  Round trip T_λ = 2·delay(grating) + 2·L_mirror·n_g/c₀; drive f = N / (T_ref − Δt).
- **BOA drive**: driver voltage with error-function edges and the given 10-90 % times between the 50 %
  points, or the recorded driver pulse (recorded trace); with a drive voltage the current is I = (U − 0.82 V)/(R + 0.87 Ω), forward voltage from the BOA1550S data
  sheet. Small-signal gain over the current from the ASE
  curve of the BOA1550S data sheet (ASE ∝ G − 1): −16.4 dB at 100 mA, −8 dB at 200 mA, −2 dB at
  400 mA, full gain from 700 mA; 0 dB at 50 mA and the off loss at 0 mA are assumptions.
- **Gain** (both directions together): G = exp(h·s_λ), h₀ − h = a·P + b·P²,
  P = Σ(G − 1)·P_in + 2·P_ASE, solved by bisection; a and b from the output powers at 3 dB and
  10 dB less gain at 900 mA (b = 0 is the usual saturation law; the BOA1550S saturates harder); at another
  current P is divided by (I − 50 mA)/(850 mA), an estimate from the injected carriers; two free corrections (gain, saturation power) are added in dB; s_λ from a
  parabolic gain curve (in dB) with the 3-dB bandwidth.
- **Carrier lifetime** τ (optional): τ·dh/dt = h₀ − h − a·P − b·P², implicit Euler; τ = 0 solves it as
  steady state.
- **ASE** per direction, one polarization: P = (F/2)·hν·(G − 1)·Δν, the broadband part in 10 bins over
  gain centre ± bandwidth.
- **Unknown quantities**: gain and saturation at the pulse current and the carrier lifetime are not in the
  data sheet. The start values are 0 dB corrections of the estimate above and an instant gain. Fit them to
  the ASE of your own BOA before you trust absolute powers.
- **One round trip**: returning light → BOA → mirror → BOA (after 2·L_mirror·n_g/c₀) → line →
  grating → BOA; losses: connectors, polarization controller, splitter with its extra loss (twice), fiber, splices,
  reflectivities. The returning pulse is broadened by D·2L·(grating bandwidth) as a Gaussian.
- **Photodiode**: P(port 1)·(1 − splitter ratio)·(50/50 share), delayed by the fiber BOA -
  splitter - photodiode and the coaxial cable (0.66 c₀). Loss of the 50/50 splitter beyond its
  share and the photodiode bandwidth are not included.
- **OSA**: mean power per resolution bandwidth = energy density per pulse × RBW × f × losses to port 4 ×
  (1 − 50/50 share). ASE density from the gain during the pulse (first and second pass); the light of
  each grating as a Gaussian line, width √(grating bandwidth² + RBW²). Noise floor not included.
- **Along the fiber**: loss to a place = parts passed + α(λ)·length, α(λ) = α(1550 nm) + change of
  0.8/λ⁴ + 7.81·10¹¹·exp(−48.48/λ) dB/km (λ in µm, textbook values for single-mode fiber). Between 1540 and 1560 nm the change is about 0.001 dB/km or less, so the round trip uses α(1550 nm).
  The way back contains only light reflected by the gratings. Photodiode: every wavelength with its
  own group delay, noise in 2-nm steps; t = 0 is light of 1550 nm from the start of the gate.
- **Mirror at the end**: every wavelength is reflected at the same place. The light beside the followed
  wavelengths returns in 120 bins (40 in the frequency scan), each with its own round trip time and
  smeared by the dispersion inside the bin. The laser line narrows from round trip to round trip down
  to one bin (about 1 nm), so its real width is not predicted; the pulse energy hardly depends on it.
- **Positions**: all wavelengths start at the centre of gravity of the resonant pulse, so they
  differ only by dispersion and grating position.
- **Not included**: optical phase, interference, Kerr effect, Rayleigh scattering, connector
  reflections, light passing gratings of other wavelengths (taken as lossless).

## Construction kit

- **Ways of the light**: between two BOAs everything is linear. For every output of a BOA or source all
  ways through the parts are followed, strongest first, until 90 dB of loss; each has a loss and a delay
  per wavelength. Closed ways through one or several BOAs are the round trips (ring: one pass through the
  BOA, linear laser: two).
- **BOA**: same gain model as above. Time goes on in blocks shorter than the shortest way from a BOA to a
  BOA. Light that arrives between the drive pulses is lost. For the linear setup the pulse energies agree
  with the model above within 1 % (test).
- **Current**: the generator sets the peak current, and the current follows the shape of its pulse. There is
  no series resistor and no threshold voltage.
- **Return loss**: light is thrown back at the entrance of the part and takes part in the simulation. Loops
  over such reflections are not listed as round trips and never set the resonance. Reflected light has no
  phase, so there is no interference. Behind a coupler or grating, side light is followed until its
  peak power falls below the chosen limit; a BOA amplifies it with its gain at that moment.
- **Time at the followed pulse**: from half of the rising edge of the drive pulse to the marked place
  (start, middle or end) of the light pulse.
- **Followed wavelength**: the closed way with the lowest loss (shortest-path search over the ports), or the
  one from a BOA to a detector. The power is the peak behind the last BOA times the loss up to the place.
- **Wavelengths**: those of gratings, sources and filters, plus 10 bins for the other light. If the other
  light can circulate, 120 bins are used; then the line width is limited by the bins.
- **Dispersion inside a channel**: a line of a grating, source or filter is smeared with a Gaussian of the
  FWHM D·length·line width, a bin of the other light with a rectangle of the width D·length·bin width, in up
  to 9 steps. Fibers with negative D take the smearing back.
- **Warning for the Kerr effect**: shown if the peak power at the entrance of a fiber of at least 1 km is 10 mW or
  more in one direction (last drive pulse, all wavelengths). Behind a grating only the reflected light counts. The
  effect itself is not calculated. The limit comes from a separate field simulation: 25 km standard fiber,
  0.1 nm line and grating, 1.14 /(W km). There the extra loss at the grating was about 0.1 dB for one pass and
  0.5 dB per round trip in a ring at 10 mW, 1.6 and 2.5 dB at 50 mW.
- **Gratings**: reflect only the followed wavelengths, Gaussian in the wavelength distance. Other light
  passes without loss.
- **Band-pass filter**: a Gaussian, or a flat band with vertical edges and 50 dB suppression outside. Real
  edges have a finite slope.
- **Pulse power**: sum over all wavelengths and the ASE for one drive pulse. Duration = width at half of the
  peak; energy = integral over the period; mean power = energy / period.
- **OSA**: right = energy per period · f; left = power arriving at this moment, which no OSA can show.
- **Steps in a long pulse**: with a mirror close to one side of the BOA, the light of the other side
  first shows weak ASE, then the light that came back from the mirror and was amplified twice. This
  strong light saturates the BOA, so less light goes to the mirror, and one mirror round trip later the
  output is lower; then the BOA recovers. The pattern repeats after two round trips of the mirror arm.
- **Oscilloscope**: time 0 = half of the rising edge of the chosen drive pulse. The drive pulse is the
  generator level times the set current. Every photodiode has its own delay (fibers, coaxial cable);
  the drive pulse is delayed by its own cable (1 m at first). On the canvas a photodiode shows the
  pulse when the light arrives, the oscilloscope shows it behind the cable.
  The start of a pulse is the last time before its peak at which it rises through half of the peak.
  After the last calculated drive pulse this pulse is repeated.
- **Photodiode bandwidth**: Gaussian response with 1/√2 of the signal at the bandwidth.
- **OTDR**: `.sor` files give one-way times (100 ps units); lengths are converted to the group index of the
  spool, so the travel time stays. Without event table, steps above 0.15 dB are searched and straight lines
  fitted between them; joints in the first 5 % of the line are not found (dead zone). The loss of the
  connector behind the last fiber is not part of the measurement.
- **Not included**: optical phase, interference, Kerr effect, Rayleigh scattering, polarization.

### Temperature, scan, power and reaction of the BOA

- **Temperature**: lengths, group indices and wavelengths are given at 20 °C. The travel time of a fiber
  changes by 7 ppm/K, a Bragg wavelength by 6.5 ppm/K (about 10 pm/K at 1550 nm). Both are typical
  values, not measured. Attenuation, dispersion and the BOA do not change.
- **Frequency scan**: an independent simulation for every frequency, evaluated at the last drive pulse.
  A real sweep keeps the light of the frequency before; this and noise are not included.
- **Reflection test**: the scan runs with and without the light thrown back at one part. The light over the
  reflection takes another time, so every wavelength gets a second, weaker resonance. Shown are the difference in time
  and strength against the usual way. "The strongest line changes" = another wavelength is the strongest and
  gained 3 dB or more. Powers are added, there is no interference between the reflection and the mirror. What a
  part reflects is taken from the light that it lets through.
- **Power at a port**: peak and energy per period of the light on each wavelength; mean power = energy
  divided by the period. "Other ASE" is all light outside the followed wavelengths.
- **Reels**: a connector that is added automatically has 0.3 dB (assumption).
- **Reaction of the BOA**: the BOA alone, one drive pulse, times from 10 % of the generator voltage.

### Light at the gratings

Behind grating *i* the share (1 - R_i) of the light goes on. The part reflected at place x_i is seen at
a place x in front of it after the way 2 x_i - x and has passed the gratings in between a second time.
Reflections between gratings are left out, as in the rest of the calculation of an array. The drawn size
of a part is only stored for the canvas and is not used in any calculation.

### Focus

The animation runs slowly while light is at the chosen part (above 3 % of the strongest light at a port, and
for a BOA as long as it is driven) and fast in between. With followed wavelengths only their light counts. This
changes only the speed of the picture, not the simulation.
