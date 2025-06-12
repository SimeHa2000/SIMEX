#ifndef HLLC_H_
#define HLLC_H_

#include "AmrLevelAdv.H"
#include "System/Euler.H"
#include <AMReX_Array4.H>
#include <AMReX_Box.H>



template <int dir>
void getSEstimates(amrex::Real &speed_L, amrex::Real &speed_R, amrex::Real &Sstar,
                   const amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &consv_values_L,
                   const amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &consv_values_R,
                   const amrex::Real                   Gamma);

template <int dir>
void getSEstimatesToro(amrex::Real &speed_L, amrex::Real &speed_R, amrex::Real &Sstar,
                    const amrex::GpuArray<amrex::Real, AmrLevelAdv:: AmrLevelAdv::NUM_STATE> &consv_values_L,
                    const amrex::GpuArray<amrex::Real, AmrLevelAdv:: AmrLevelAdv::NUM_STATE> &consv_values_R,
                    const amrex::Real Gamma);

template <int dir>
void getHLLCStarState(amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>       &consHLLCStar,
                      const amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &consv_values,
                      const amrex::Real speed_dir, const amrex::Real Sstar,
                      const amrex::Real Gamma);


template <int dir>
void getHLLCFlux_dim(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                                    const amrex::Array4<amrex::Real> &consArray,
                                    amrex::Real                 Gamma);


AMREX_FORCE_INLINE
void getHLLCFlux(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                 const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma, int dir)
{

    if (dir == 0)
    {
        getHLLCFlux_dim<0>(bx, fluxArr, consArray, Gamma);
    }

#if AMREX_SPACEDIM >= 2
    else if (dir == 1)
    {
        getHLLCFlux_dim<1>(bx, fluxArr, consArray, Gamma);
    }
#endif

#if AMREX_SPACEDIM == 3
    else
    {
        getHLLCFlux_dim<2>(bx, fluxArr, consArray, Gamma);
    }
#endif
}

template <int dir>
void getHLLCFluxRecon_dim(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma);

AMREX_FORCE_INLINE
void getHLLCFluxRecon(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, 
                amrex::Real Gamma, int dir)
{

    if (dir == 0)
    {
        getHLLCFluxRecon_dim<0>(bx, fluxArr, consArrayReconsL, consArrayReconsR, Gamma);
    }

#if AMREX_SPACEDIM >= 2
    else if (dir == 1)s
    {
        getHLLCFluxRecon_dim<1>(bx, fluxArr, consArrayReconsL, consArrayReconsR, Gamma);
    }
#endif

#if AMREX_SPACEDIM == 3
    else
    {
        getHLLCFluxRecon_dim<2>(bx, fluxArr, consArrayReconsL, consArrayReconsR, Gamma);
    }
#endif
}

#endif