#ifndef VISCOUS_H_
#define VISCOUS_H_

#include "AmrLevelAdv.H"
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <System/Euler.H>

void getViscousFlux(const amrex::MultiFab& Sborder,
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& viscFluxes, 
    const amrex::GpuArray<amrex::Real, BL_SPACEDIM> dx, const amrex::Real Gamma);

amrex::Real getViscousDt(const amrex::MultiFab& Sborder, 
                         const amrex::GpuArray<amrex::Real, BL_SPACEDIM> dx, 
                         const amrex::Real Gamma);

void getCornerGradients(const amrex::MultiFab& Sborder,
                        amrex::GpuArray<amrex::MultiFab, AMREX_SPACEDIM>& cornerGradients, 
                        const amrex::GpuArray<amrex::Real, BL_SPACEDIM> dx);

void getViscousTerms(const amrex::MultiFab& Sborder, const amrex::MultiFab &expSborder,
                     amrex::MultiFab& viscousTerms, const amrex::GpuArray<amrex::Real, BL_SPACEDIM> dx, 
                     const amrex::DistributionMapping &dmap);

#endif