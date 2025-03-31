#include "HLLC.H"
#include "Euler.H"
#include "AmrLevelAdv.H"


template <int dir>
void getSEstimates(amrex::Real &speed_L, amrex::Real &speed_R, amrex::Real &Sstar,
                   const amrex::Array4<const amrex::Real> &consv_values_L,
                   const amrex::Array4<const amrex::Real> &consv_values_R,
                   const amrex::Real Gamma, int i, int j, int k)
{
    const amrex::Real rhoL = consv_values_L(i, j, k, 0);
    const amrex::Real rhoR = consv_values_R(i, j, k, 0);

    auto primsL = ConsToPrim(consv_values_L, Gamma, i, j, k);
    auto primsR = ConsToPrim(consv_values_R, Gamma, i, j, k);

    const amrex::Real cL = std::sqrt(Gamma * primsL[1 + AMREX_SPACEDIM] / rhoL);
    const amrex::Real cR = std::sqrt(Gamma * primsR[1 + AMREX_SPACEDIM] / rhoR);

    const amrex::Real = uL = primL[1 + dir];
    const amrex::Real = uR = primR[1 + dir];
    
    amrex::Real Splus = amrex::max(std::abs(uL) + cL, std::abs(uR) + cR);

    speed_L = -Splus;
    speed_R = Splus;

    AMREX_ASSERT((rhoL * (speed_L - uL) - rhoR * (speed_R - uR)) != 0);

    Sstar = (pR - pL + rhoL * uL * (speed_L - uL) - rhoR * uR * (speed_R - uR)) /
            (rhoL * (speed_L - uL) - rhoR * (speed_R - uR));
}

template <int dir>
void getHLLCStarState(amrex::GpuArray<amrex::Real> &consHLLCStar,
                      const amrex::Array4<const amrex::Real> &consv_values,
                      const amrex::Real speed_dir, const amrex::Real Sstar, const amrex::Real Gamma, int i, int j, int k){

    
    const amrex::Real rhoK = consv_values(i, j, k, 0);
    const amrex::Real EK = consv_values(i, j, k, 1 + ANREX_SPACEDIM);
    
    auto primsK = ConsToPrim(consv_values, Gamma, i, j, k);

    const amrex::Real uK = primsK[1 + dir];
    const amrex::Real pK = primsK[1 + AMREX_SPACEDIM];

    const amrex::Real pK = (Gamma - 1.0) * (EK - 0.5 * uK * uK * rho);

    amrex::Real A = rho * (speed_dir - uK) / (speed_dir - Sstar);
    
    consHLLCStar[0] = A;
    consHLLCStar[1 + dir] = A * Sstar; 
    consHLLCStar[1 + AMREX_SPACEDIM] = A * (E/rho + (Sstar - u) * (Sstar + p / (rho * (Sstar - uK)));
}


template <int dir>
void getHLLCFlux(box &bx, const amrex::Array4<amrex::Real> &fluxArr, 
    amrex::Array4<amrex::Real>& consArray, Real Gamma){

    const int i_off = (dir == 0) ? 1 : 0;
    const int j_off = (dir == 1) ? 1 : 0;
    const int k_off = (dir == 2) ? 1 : 0;


    //Get the wave speed estimate (from Toro)
    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k){
        Real speed_L;
        Real speed_R;
        Real Sstar;

        getSEstimates(speed_L, speed_R, Sstar, consState_L, consState_R, Gamma, i, j, k);

        //Get the fluxes
        if(0 <= speed_L){
            const auto eulerFluxL = getEulerFlux(consState_L, Gamma, i - i_off, j - j_off, k - k_off);

            for(int n=0; n< NUM_STATE; ++n){
                fluxArr(i, j, k, n) = eulerFluxL[n];
            }
        }

        else if (speed_L <= 0 && 0 <= Sstar){
            const auto eulerFluxL = getEulerFlux(consState_L, Gamma, i - i_off, j - j_off, k - k_off);
            amrex::GpuArray<amrex::Real, NUM_COMP> consHLLCStarL;
            
            getHLLCStarState(consHLLCStarL, consState_L, speed_L, Sstar, Gamma, i - i_off, j - j_off, k - k_off);
            
            for(int n=0; n< NUM_STATE; ++n){
                fluxArr(i, j, k, n) = eulerFluxL[n] + speed_L * (consHLLCStarL[n] - consState_L(i - i_off, j - j_off, k - k_off, n));
            }
        }

        else if (speed_interm <= 0 && 0 <= speed_R){
            const auto eulerFluxR = getEulerFlux(consState_R, Gamma, i, j, k);
            amrex::GpuArray<amrex::Real, NUM_COMP> consHLLCStarR;
            
            getHLLCStarState(consHLLCStarR, consState_R, speed_R, Sstar, Gamma, i, j, k);
            
            for(int n=0; n< NUM_STATE; ++n){
                fluxArr(i, j, k, n) = eulerFluxR[n] + speed_R * (consHLLCStarR[n] - consState_R(i, j, k, n));
            }
        }

        else if (0 >= speed_R){
            const auto eulerFluxR = getEulerFlux(consState_R, Gamma, i, j, k);
            
            for(int n=0; n< NUM_STATE; ++n){
                fluxArr(i, j, k, n) = eulerFluxR[n];
            }
        }

        else{
            AMREX_ASSERT(false);
        }

        }
    );
    

}