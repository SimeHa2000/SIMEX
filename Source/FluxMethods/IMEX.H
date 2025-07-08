#ifndef IMEX_H_
#define IMEX_H_

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>

#include "AmrLevelAdv.H"
#include "System/Euler.H"
#include "BoundaryConditions.H"

template <int dir>
void getExplicitRusanovFlux_dim(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma);


AMREX_FORCE_INLINE
void getExplicitRusanovFlux(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                            const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma, int dir)
    {
    
        if (dir == 0)
        {
            getExplicitRusanovFlux_dim<0>(bx, fluxArr, consArray, Gamma);
        }
    
    #if AMREX_SPACEDIM >= 2
        else if (dir == 1)
        {
            getExplicitRusanovFlux_dim<1>(bx, fluxArr, consArray, Gamma);
        }
    #endif
    
    #if AMREX_SPACEDIM == 3
        else
        {
            getExplicitRusanovFlux_dim<2>(bx, fluxArr, consArray, Gamma);
        }
    #endif
    }

template <int dir>
void getExplicitRusanovFluxRecons_dim(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma);


AMREX_FORCE_INLINE
void getExplicitRusanovFluxRecons(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma, int dir)
    {
    
        if (dir == 0)
        {
            getExplicitRusanovFluxRecons_dim<0>(bx, fluxArr, consArrayReconsL, consArrayReconsR, Gamma);
        }
    
    #if AMREX_SPACEDIM >= 2
        else if (dir == 1)
        {
            getExplicitRusanovFluxRecons_dim<1>(bx, fluxArr, consArrayReconsL, consArrayReconsR, Gamma);
        }
    #endif
    
    #if AMREX_SPACEDIM == 3
        else
        {
            getExplicitRusanovFluxRecons_dim<2>(bx, fluxArr, consArrayReconsL, consArrayReconsR, Gamma);
        }
    #endif
    }

void initialisePicardVars(const amrex::MultiFab &cons, const amrex::MultiFab &expCons,
                      amrex::MultiFab &picardVars, amrex::Real Gamma, amrex::Real dt, 
                      const amrex::Geometry &geom, const amrex::Vector<amrex::BCRec> &bc);

void solvePicardVariables(const amrex::MultiFab &cons, const amrex::MultiFab &expCons, 
                      amrex::MultiFab &picardVars, amrex::Real Gamma, amrex::Real dt, 
                      const amrex::Geometry &geom, const amrex::BoxArray &grids,
                      const amrex::DistributionMapping &dmap, const amrex::Vector<amrex::BCRec> &bc,
                      int finest_level, int amrlev, externalBC externalBCtype);


#endif

// Setting boundary conditions -- to 1.0
            // for (int ilev = 0; ilev < nlevels; ++ilev)
            // {
            //     for (amrex::MFIter mfi(solution[ilev]); mfi.isValid(); ++mfi)
            //     {
            //         const amrex::Box& bx = mfi.validbox();
            //         const auto& arr = solution[ilev].array(mfi);
                
            //         const amrex::Box& domain = geom.Domain();
                
            //         amrex::ParallelFor(solution[ilev][mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            //         // only setting cells on the boundary and not inside the domain
            //             if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) {
            //                 arr(i,j,k) = 1.0;
            //             }
            //         });
            //     }
            // }