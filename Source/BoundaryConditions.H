#ifndef BOUNDARYCONDITIONS_H_
#define BOUNDARYCONDITIONS_H_

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParmParse.H>

enum externalBC 
{
    transmissive,
    gresho
};

inline externalBC externalBCNameString(const std::string &name)
{
    if (name == "transmissive")
        return transmissive;
    else if (name == "gresho")
        return gresho;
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

#endif