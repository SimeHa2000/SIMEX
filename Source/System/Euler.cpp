#include "Euler.H"

amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>
ConsToPrim(const amrex::Array4<const amrex::Real> &cons, amrex::Real Gamma, int i, int j,
           int k)
{

    amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> prims;

    // density
    prims[0] = cons(i, j, k, 0);

    AMREX_D_TERM(prims[1] = cons(i, j, k, 1) / cons(i, j, k, 0);
                 , prims[2] = cons(i, j, k, 2) / cons(i, j, k, 0);
                 , prims[3] = cons(i, j, k, 3) / cons(i, j, k, 0);)

    // get u square
    amrex::Real uSquared
        = AMREX_D_TERM(prims[1] * prims[1], +prims[2] * prims[2], +prims[3] * prims[3]);
    // pressure
    prims[1 + AMREX_SPACEDIM]
        = (Gamma - 1)
          * (cons(i, j, k, 1 + AMREX_SPACEDIM) - 0.5 * cons(i, j, k, 0) * fabs(uSquared));

    return prims;
}

amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE>
ConsToPrim(const amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons, amrex::Real Gamma)
{

    amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> prims;

    // density
    prims[0] = cons[0];

    AMREX_D_TERM(prims[1] = cons[1] / cons[0];, 
                 prims[2] = cons[2] / cons[0];, 
                 prims[3] = cons[3] / cons[0];)

    // get u square
    amrex::Real uSquared
        = AMREX_D_TERM(prims[1] * prims[1], +prims[2] * prims[2], +prims[3] * prims[3]);
    // pressure

    prims[1 + AMREX_SPACEDIM]
        = (Gamma - 1) * (cons[1 + AMREX_SPACEDIM] - 0.5 * cons[0] * fabs(uSquared));

    return prims;
}

amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE>
primsToCons(const amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &prims, amrex::Real Gamma)
{

    amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> cons;

    // density
    cons[0] = prims[0];

    AMREX_D_TERM(
        cons[1] = prims[0] * prims[1];,
        cons[2] = prims[0] * prims[2];,
        cons[3] = prims[0] * prims[3];
    );

    // get u square
    amrex::Real uSquared
        = AMREX_D_TERM(prims[1] * prims[1], +prims[2] * prims[2], +prims[3] * prims[3]);

    // Energy
    cons[1 + AMREX_SPACEDIM]
        = 0.5 * prims[0] * fabs(uSquared) + prims[1 + AMREX_SPACEDIM] / (Gamma - 1);

    return cons;
}

// Explicit instantiations for 1D, 2D, and 3D
template amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> getEulerFlux<0>(
    amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>&, amrex::Real);

template amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> getEulerFlux<1>(
    amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>&, amrex::Real);

template amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> getEulerFlux<2>(
    amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>&, amrex::Real);

template <int dir>
amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> getEulerFlux(amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons, amrex::Real Gamma)
{
    amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> flux;

    const amrex::Real rho = cons[0];
    const amrex::Real mom = cons[1 + dir];
    const amrex::Real E   = cons[1 + AMREX_SPACEDIM];

    auto prims = ConsToPrim(cons, Gamma);
    const amrex::Real p = prims[1 + AMREX_SPACEDIM];

    flux[0] = mom;

    AMREX_D_TERM(flux[1] = cons[1] * cons[1 + dir] / rho;, 
                 flux[2] = cons[2] * cons[1 + dir] / rho;,
                 flux[3] = cons[3] * cons[1 + dir] / rho;);

    flux[1 + dir] += p;

    flux[1 + AMREX_SPACEDIM] = (E + p) * mom / rho;

    return flux;
}

amrex::Real getMaxWaveSpeed(const amrex::MultiFab &S_new, const amrex::Real Gamma)
{
    amrex::Real velMax     = 0.0;
    amrex::Real wave_speed = 0.0;

    for (amrex::MFIter mfi(S_new, true); mfi.isValid(); ++mfi)
    {

        const amrex::Box  &bx      = mfi.tilebox();
        const auto &consArr = S_new.array(mfi);

        const auto lo = lbound(bx);
        const auto hi = ubound(bx);

        ParallelFor( bx,[=, &velMax, &wave_speed] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> prims
                    = ConsToPrim(consArr, Gamma, i, j, k);

                amrex::Real soundSpeed
                    = std::sqrt(Gamma * prims[1 + AMREX_SPACEDIM] / consArr(i, j, k, 0));

                amrex::Real vMag = AMREX_D_TERM(
                    prims[1] * prims[1], +prims[2] * prims[2], +prims[3] * prims[3]);

                wave_speed = soundSpeed + std::fabs(std::sqrt(vMag)); 

                if (wave_speed > velMax)
                {
                    velMax = wave_speed;
                }

            });
    }
    return velMax;
}


amrex::Real getMaxIMEXSpeed(const amrex::MultiFab &S_new, const amrex::Real Gamma)
{
    amrex::Real velMax     = 0.0;
    amrex::Real wave_speed = 0.0;

    for (amrex::MFIter mfi(S_new, true); mfi.isValid(); ++mfi)
    {

        const amrex::Box  &bx      = mfi.tilebox();
        const auto &consArr = S_new.array(mfi);

        const auto lo = lbound(bx);
        const auto hi = ubound(bx);

        ParallelFor( bx,[=, &velMax, &wave_speed] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> prims
                    = ConsToPrim(consArr, Gamma, i, j, k);

                amrex::Real vMag = AMREX_D_TERM(
                    prims[1] * prims[1], +prims[2] * prims[2], +prims[3] * prims[3]);

                wave_speed = 2.0 * std::sqrt(vMag); // s
                //wave_speed = std::max(fabs(prims[0]), fabs(prims[1]));

                if (wave_speed > velMax)
                {
                    velMax = wave_speed;
                }
            });
    }
    return velMax;
}

template amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> getExplicitIMEXFlux<0>(amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons,
                    amrex::Real Gamma);

template amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> getExplicitIMEXFlux<1>(amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons,
                    amrex::Real                                           Gamma);

template amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> getExplicitIMEXFlux<2>(amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons,
                    amrex::Real                                           Gamma);

template <int dir>
amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> getExplicitIMEXFlux(amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons, amrex::Real Gamma)
{
    amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> flux;

    const amrex::Real rho = cons[0];
    const amrex::Real mom = cons[1 + dir];
    const amrex::Real E   = cons[1 + AMREX_SPACEDIM];

    auto prims = ConsToPrim(cons, Gamma);
    const amrex::Real p = prims[1 + AMREX_SPACEDIM];

    flux[0] = mom;

    AMREX_D_TERM(flux[1] = cons[1] * cons[1 + dir] / rho;, 
                 flux[2] = cons[2] * cons[1 + dir] / rho;,
                 flux[3] = cons[3] * cons[1 + dir] / rho;);

                 

    amrex::Real vMag = AMREX_D_TERM(prims[1] * prims[1], +prims[2] * prims[2], 
                                    +prims[3] * prims[3]);

    amrex::Real kinetic = 0.5 * rho * vMag;

    flux[1 + AMREX_SPACEDIM] = prims[1 + dir] * kinetic;
    
    return flux;
}


amrex::Real getTemperature(const amrex::Real rho, amrex::Real pressure, amrex::Real gasConstant)
{
    return pressure / (rho * gasConstant);
}

amrex::Real getTemperature(const amrex::Array4<const amrex::Real> &cons, int i, int j, int k, amrex::Real Gamma, amrex::Real gasConstant)
{
    ConsToPrim(cons, Gamma, i, j, k);

    amrex::Real rho = cons(i, j, k, 0);
    amrex::Real pressure = cons(i, j, k, 1 + AMREX_SPACEDIM);
    amrex::Real temperature = pressure / (rho * gasConstant);

    return temperature;
}
