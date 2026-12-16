[PowerTypeDictionary]@{
    Keys        = @("phoenix", "phoenix-cpu", "phoenix-gpu");
    Name        = "PHOENIX";
    Description = "A high-performance solver for the 2D nonlinear Schroedinger equation.";
    Platforms   = [Platforms]::All;
    State       = [DictionaryState]::Experimental -bor [DictionaryState]::Incomplete;
    Source      = "PHOENIX: A High-Performance Solver for the Gross-Pitaevskii Equation";
    Url         = "https://github.com/Schumacher-Group-UPB/PHOENIX";
    Parameters  = @(
        [CommandParameter]@{
            Name        = "cpu/gpu";
            Keys        = @("cpu", "gpu");
            Description = "Run a simulation using PHOENIX with the specified parameters.";
            Parameters  = @(

                # Path and Configuration
                [ValueParameter]@{ 
                    Keys = @("--path"); 
                    Name = "path"; 
                    Description = "Output directory for simulation data."; 
                },
                [ValueParameter]@{ 
                    Keys = @("--config"); 
                    Name = "config"; 
                    Description = "Configuration file(s) to load.";
                },

                # Output
                [ValueParameter]@{ 
                    Keys = @("--process"); 
                    Name = "process"; 
                    Description = "'output <WHAT> every <X> [exactly]' for files ('type npy|ash|txt', 'precision <n>'), '<channel> every <X> [exactly]' or '<channel> at <t>... [exactly]' for gui|points|cuts|stats|history|series|stability.";
                },
                [ValueParameter]@{ 
                    Keys = @("--output"); 
                    Name = "output"; 
                    Description = "Alias of '--process output': '<WHAT> every <X> [exactly]', 'type npy|ash|txt', 'precision <n>'.";
                },
                # Grid and Time Settings
                [ValueParameter]@{ 
                    Keys = @("--N", "--gridsize"); 
                    Name = "grid size"; 
                    Description = "Spatial grid dimensions.";
                },
                [ValueParameter]@{ 
                    Keys = @("--solver"); 
                    Name = "solver"; 
                    Description = "Scheme + launch shape + adaptive control, e.g. 'RK4 fused subgrid 2 2' or 'DP45 adaptive tol 1e-6 min 1e-3 max 0.5'.";
                },
                [ValueParameter]@{ 
                    Keys = @("--L", "--gridlength", "--xmax"); 
                    Name = "system size"; 
                    Description = "Physical dimensions of the system.";
                },
                [ValueParameter]@{ 
                    Keys = @("--time"); 
                    Name = "time"; 
                    Description = "End time, fixed step and optional schedule: '<END> [step <DT>] [at <T> step <DT> ...]'.";
                },

                # Iteration is configured through --solver above.

                # Physics Parameters
                [ValueParameter]@{ 
                    Keys = @("--gammaC", "--gamma_C", "--gammac", "--gamma_c"); 
                    Name = "gammaC"; 
                    Description = "Wavefunction damping coefficient.";
                },
                [ValueParameter]@{ 
                    Keys = @("--gammaR", "--gamma_R", "--gamma_r", "--gammar"); 
                    Name = "gammaR"; 
                    Description = "Reservoir damping coefficient.";
                },
                [ValueParameter]@{ 
                    Keys = @("--gc", "--g_c"); 
                    Name = "gc"; 
                    Description = "Nonlinear interaction coefficient (wavefunction).";
                },
                [ValueParameter]@{ 
                    Keys = @("--gr", "--g_r"); 
                    Name = "gr"; 
                    Description = "Nonlinear interaction coefficient (reservoir).";
                },
                [ValueParameter]@{ 
                    Keys = @("--R"); 
                    Name = "R"; 
                    Description = "Relaxation rate for the wavefunction.";
                },
                [ValueParameter]@{ 
                    Keys = @("--g_pm", "--g_PM", "--gpm"); 
                    Name = "g_pm"; 
                    Description = "TE/TM splitting coefficient.";
                },
                [ValueParameter]@{ 
                    Keys = @("--deltaLT", "--delta_LT", "--deltalt", "--dlt"); 
                    Name = "deltaLT"; 
                    Description = "TE/TM splitting energy difference.";
                },
                # Initial State
                [ValueParameter]@{ 
                    Keys = @("--initRandom", "--iR"); 
                    Name = "initRandom"; 
                    Description = "Randomly initialize Psi with amplitude and seed.";
                },
                [ValueParameter]@{ 
                    Keys = @("--fft"); 
                    Name = "fft"; 
                    Description = "FFT filter cadence: '[every <X> [it|ps|s]]' (off by default).";
                },

                # SI and Scaled Constants
                [ValueParameter]@{ 
                    Keys = @("--hbar"); 
                    Name = "hbar"; 
                    Description = "Planck constant (SI units).";
                },
                [ValueParameter]@{ 
                    Keys = @("--e", "--electron_charge"); 
                    Name = "e"; 
                    Description = "Electron charge (SI units).";
                },
                [ValueParameter]@{ 
                    Keys = @("--m_e", "--me", "--electron_mass"); 
                    Name = "m_e"; 
                    Description = "Electron mass (SI units).";
                },
                [ValueParameter]@{ 
                    Keys = @("--m_eff", "--meff"); 
                    Name = "m_eff"; 
                    Description = "Effective mass (scaled).";
                },
                [ValueParameter]@{ 
                    Keys = @("--hbar_scaled", "--hbarscaled", "--hbars"); 
                    Name = "hbar_scaled"; 
                    Description = "Scaled Planck constant.";
                },

                # Boundary
                [ValueParameter]@{ 
                    Keys = @("--boundary"); 
                    Name = "boundary"; 
                    Description = "Boundary conditions for x and y directions.";
                },

                # Time Control
                [ValueParameter]@{ 
                    Keys = @("--imagTime"); 
                    Name = "imagTime"; 
                    Description = "Use imaginary time propagation with normalization.";
                },
                [ValueParameter]@{ 
                    Keys = @("--t0"); 
                    Name = "t0"; 
                    Description = "Initial time of simulation.";
                },

                # Envelopes
                [CommandParameter]@{ 
                    Keys = @("--pump"); 
                    Name = "pump"; 
                    Description = "Define pump envelope (supports spatial and temporal forms).";
                },
                [CommandParameter]@{ 
                    Keys = @("--pulse"); 
                    Name = "pulse"; 
                    Description = "Define pulse envelope (spatial and temporal).";
                },
                [CommandParameter]@{ 
                    Keys = @("--potential"); 
                    Name = "potential"; 
                    Description = "Define potential envelope (spatial and temporal).";
                },
                [CommandParameter]@{ 
                    Keys = @("--fftMask"); 
                    Name = "fftMask"; 
                    Description = "Define FFT mask envelope (spatial only).";
                },
                [CommandParameter]@{ 
                    Keys = @("--initialState", "--initState", "--iS"); 
                    Name = "initialState"; 
                    Description = "Define initial state envelope.";
                },
                [CommandParameter]@{ 
                    Keys = @("--initialReservoir", "--initReservoir"); 
                    Name = "initialReservoir"; 
                    Description = "Define initial reservoir envelope.";
                },

                # Stochastic
                [ValueParameter]@{ 
                    Keys = @("--dw"); 
                    Name = "dw"; 
                    Description = "Stochastic noise amplitude.";
                },

                # Render / Visual
                [FlagParameter]@{ 
                    Keys = @("-nosfml", "-norender"); 
                    Name = "disable rendering"; 
                    Description = "Disable SFML visualization.";
                },

                # Threading
                [ValueParameter]@{ 
                    Keys = @("--threads"); 
                    Name = "threads"; 
                    Description = "Number of OpenMP threads to use.";
                },

                # Reservoir Control
                [FlagParameter]@{ 
                    Keys = @("-noReservoir"); 
                    Name = "noReservoir"; 
                    Description = "Disable reservoir usage.";
                 }
            );
        }
    )
}