#ifndef METHOD_H
#define METHOD_H

#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <string>

enum method 
{
    HLLC,
    IMEX
};

inline method methodNameString(const std::string &name)
{
    if (name == "HLLC")
        return HLLC;
    else if (name == "IMEX")
        return IMEX;
    else
    {
        amrex::Abort("Invalid numerical method \"" + name
                     + "\". Valid options are "
                       "HLLC, and IMEX");
        return HLLC;
    }
}

#endif