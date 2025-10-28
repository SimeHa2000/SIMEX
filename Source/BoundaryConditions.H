#ifndef BOUNDARYCONDITIONS_H_
#define BOUNDARYCONDITIONS_H_

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParmParse.H>

enum externalBC 
{
    transmissive,
    gresho,
    compressibleMixingLayer,
    periodic,
    transXperY
};

inline externalBC externalBCNameString(const std::string &name)
{
    if (name == "transmissive")
        return transmissive;
    else if (name == "gresho")
        return gresho;
    else if (name == "compressibleMixingLayer")
        return compressibleMixingLayer;
    else if (name == "periodic")
        return periodic;
    else if (name == "transmissiveXperiodicY")
        return transXperY;
    else
    {
        amrex::Abort("Invalid boundary conditions \"" + name
                     + "\". Default: transmissive");
        return transmissive;
    }
}


void ApplyDirichletBC_2D(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real bc_value);
void ApplyGreshoBC_2D(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real Gamma);
void ApplyGreshoBC_Picard(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real Gamma);

amrex::Real initDelta(amrex::Real y, amrex::Real time);
void CompressibleMixingLayer_BC(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real Gamma, amrex::Real time);

#endif