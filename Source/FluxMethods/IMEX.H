#ifndef IMEX_H_
#define IMEX_H_

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>

#include "AmrLevelAdv.H"
#include "System/Euler.H"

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

void solvePicardVariables(const amrex::MultiFab &cons, const amrex::MultiFab &expCons, 
                      amrex::MultiFab &picardVars, amrex::Real Gamma, amrex::Real dt, 
                      const amrex::Geometry &geom, const amrex::BoxArray &grids,
                      const amrex::DistributionMapping &dmap, const amrex::Vector<amrex::BCRec> &bc);


#endif