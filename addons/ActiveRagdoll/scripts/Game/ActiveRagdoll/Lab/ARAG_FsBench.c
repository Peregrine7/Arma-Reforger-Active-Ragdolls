//------------------------------------------------------------------------------------------------
//! JITTER LAB "fsbench" job: how much script time one FEATHERSTONE step (articulated-body algorithm,
//! reduced coordinates: joints exact by construction, no iterations, mass ratios irrelevant) costs for a
//! ragdoll-sized tree. Deliberately UNOPTIMISED (full 6x6 spatial transforms, no use of the joint axis
//! sparsity) so the number is an upper bound. Fixed base, gravity as base acceleration, revolute joints
//! about local z, links 10 cm apart, 6 limbs of links/6 each hanging off link 0.
//! Job keys: links 36, passes 200 (steps timed back to back)
//------------------------------------------------------------------------------------------------
class ARAG_FsBench
{
	int m_iN;
	protected ref array<int> m_aP = {};
	protected ref array<float> m_aQ = {};
	protected ref array<float> m_aQd = {};
	protected ref array<float> m_aQdd = {};
	protected ref array<float> m_aTau = {};
	protected ref array<float> m_aD = {};
	protected ref array<float> m_aUu = {};
	protected ref array<float> m_aX = {};		//!< n x 36: parent -> link spatial transform
	protected ref array<float> m_aIA = {};		//!< n x 36: articulated inertia
	protected ref array<float> m_aPA = {};		//!< n x 6: articulated bias force
	protected ref array<float> m_aV = {};		//!< n x 6
	protected ref array<float> m_aC = {};		//!< n x 6
	protected ref array<float> m_aA = {};		//!< n x 6
	protected ref array<float> m_aU = {};		//!< n x 6
	protected float m_I[36];					//!< every link's spatial inertia (2 kg rod-ish)

	void Init(int n)
	{
		m_iN = n;
		m_aP.Clear();
		int limb = n / 6;
		if (limb < 1)
			limb = 1;
		for (int i = 0; i < n; i++)
		{
			int p = i - 1;
			if (i > 0 && (i - 1) % limb == 0)
				p = 0;
			m_aP.Insert(p);
		}
		Fill(m_aQ, n, 0.1);
		Fill(m_aQd, n, 0);
		Fill(m_aQdd, n, 0);
		Fill(m_aTau, n, 0);
		Fill(m_aD, n, 0);
		Fill(m_aUu, n, 0);
		Fill(m_aX, n * 36, 0);
		Fill(m_aIA, n * 36, 0);
		Fill(m_aPA, n * 6, 0);
		Fill(m_aV, n * 6, 0);
		Fill(m_aC, n * 6, 0);
		Fill(m_aA, n * 6, 0);
		Fill(m_aU, n * 6, 0);
		// spatial inertia about the link origin: mass 2, centre 5 cm along y, rotational 0.01 / 0.002 / 0.01
		float m = 2;
		vector cm = Vector(0, 0.05, 0);
		for (int k = 0; k < 36; k++)
			m_I[k] = 0;
		m_I[0] = 0.01 + m * (cm[1] * cm[1] + cm[2] * cm[2]);
		m_I[7] = 0.002 + m * (cm[0] * cm[0] + cm[2] * cm[2]);
		m_I[14] = 0.01 + m * (cm[0] * cm[0] + cm[1] * cm[1]);
		// m * cx block (upper right) and its transpose (lower left), m * 1 (lower right)
		float cx[9];
		cx[0] = 0; cx[1] = -cm[2]; cx[2] = cm[1];
		cx[3] = cm[2]; cx[4] = 0; cx[5] = -cm[0];
		cx[6] = -cm[1]; cx[7] = cm[0]; cx[8] = 0;
		for (int r = 0; r < 3; r++)
		{
			for (int c = 0; c < 3; c++)
			{
				m_I[r * 6 + 3 + c] = m * cx[r * 3 + c];
				m_I[(3 + c) * 6 + r] = m * cx[r * 3 + c];
			}
			m_I[(3 + r) * 6 + 3 + r] = m;
		}
	}

	protected static void Fill(array<float> a, int n, float v)
	{
		a.Clear();
		for (int i = 0; i < n; i++)
			a.Insert(v);
	}

	//! out(6) = M(6x6 at mo) * v(6 at vo)
	protected static void MulMV(array<float> M, int mo, array<float> v, int vo, float res[6])
	{
		for (int r = 0; r < 6; r++)
		{
			float s = 0;
			for (int c = 0; c < 6; c++)
				s += M[mo + r * 6 + c] * v[vo + c];
			res[r] = s;
		}
	}

	//! out(6) = M(6x6 at mo)^T * v(6)
	protected static void MulMtV(array<float> M, int mo, float v[6], float res[6])
	{
		for (int c = 0; c < 6; c++)
		{
			float s = 0;
			for (int r = 0; r < 6; r++)
				s += M[mo + r * 6 + c] * v[r];
			res[c] = s;
		}
	}

	//! motion cross: out = v x m
	protected static void CrossM(float v[6], float m[6], float res[6])
	{
		vector w = Vector(v[0], v[1], v[2]);
		vector lv = Vector(v[3], v[4], v[5]);
		vector mw = Vector(m[0], m[1], m[2]);
		vector mv = Vector(m[3], m[4], m[5]);
		vector a = ARAG_RagdollEntity.Cross(w, mw);
		vector b = ARAG_RagdollEntity.Cross(w, mv) + ARAG_RagdollEntity.Cross(lv, mw);
		res[0] = a[0]; res[1] = a[1]; res[2] = a[2];
		res[3] = b[0]; res[4] = b[1]; res[5] = b[2];
	}

	//! force cross: out = v x* f
	protected static void CrossF(float v[6], float f[6], float res[6])
	{
		vector w = Vector(v[0], v[1], v[2]);
		vector lv = Vector(v[3], v[4], v[5]);
		vector fn = Vector(f[0], f[1], f[2]);
		vector ff = Vector(f[3], f[4], f[5]);
		vector a = ARAG_RagdollEntity.Cross(w, fn) + ARAG_RagdollEntity.Cross(lv, ff);
		vector b = ARAG_RagdollEntity.Cross(w, ff);
		res[0] = a[0]; res[1] = a[1]; res[2] = a[2];
		res[3] = b[0]; res[4] = b[1]; res[5] = b[2];
	}

	//! One articulated-body-algorithm step + semi-implicit Euler
	void Step(float dt)
	{
		int n = m_iN;
		float tmp[6];
		float tmp2[6];
		float vj[6];
		float vi[6];
		float iv[6];
		// pass 1: transforms, velocities, bias terms
		for (int i = 0; i < n; i++)
		{
			float q = m_aQ[i];
			float cs = Math.Cos(q);
			float sn = Math.Sin(q);
			// X = [E 0; -E rx  E], E = rotation about z by q, r = (0, 0.1, 0)
			float E[9];
			E[0] = cs; E[1] = sn; E[2] = 0;
			E[3] = -sn; E[4] = cs; E[5] = 0;
			E[6] = 0; E[7] = 0; E[8] = 1;
			float rx[9];
			rx[0] = 0; rx[1] = 0; rx[2] = 0.1;
			rx[3] = 0; rx[4] = 0; rx[5] = 0;
			rx[6] = -0.1; rx[7] = 0; rx[8] = 0;
			int xo = i * 36;
			for (int r = 0; r < 3; r++)
			{
				for (int c = 0; c < 3; c++)
				{
					float erx = 0;
					for (int k = 0; k < 3; k++)
						erx += E[r * 3 + k] * rx[k * 3 + c];
					m_aX[xo + r * 6 + c] = E[r * 3 + c];
					m_aX[xo + r * 6 + 3 + c] = 0;
					m_aX[xo + (3 + r) * 6 + c] = -erx;
					m_aX[xo + (3 + r) * 6 + 3 + c] = E[r * 3 + c];
				}
			}
			for (int z = 0; z < 6; z++)
				vj[z] = 0;
			vj[2] = m_aQd[i];
			int p = m_aP[i];
			if (p >= 0)
				MulMV(m_aX, xo, m_aV, p * 6, vi);
			else
			{
				for (int z2 = 0; z2 < 6; z2++)
					vi[z2] = 0;
			}
			for (int z3 = 0; z3 < 6; z3++)
			{
				vi[z3] = vi[z3] + vj[z3];
				m_aV[i * 6 + z3] = vi[z3];
			}
			CrossM(vi, vj, tmp);
			for (int z4 = 0; z4 < 6; z4++)
				m_aC[i * 6 + z4] = tmp[z4];
			for (int k2 = 0; k2 < 36; k2++)
				m_aIA[xo + k2] = m_I[k2];
			for (int r2 = 0; r2 < 6; r2++)
			{
				float s = 0;
				for (int c2 = 0; c2 < 6; c2++)
					s += m_I[r2 * 6 + c2] * vi[c2];
				iv[r2] = s;
			}
			CrossF(vi, iv, tmp);
			for (int z5 = 0; z5 < 6; z5++)
				m_aPA[i * 6 + z5] = tmp[z5];
			// a little joint damping as the "torque"
			m_aTau[i] = -0.5 * m_aQd[i];
		}
		// pass 2: articulated inertias, leaf to root
		float Ia[36];
		float T[36];
		float pa[6];
		for (int j = n - 1; j >= 0; j--)
		{
			int jo = j * 36;
			for (int u0 = 0; u0 < 6; u0++)
				m_aU[j * 6 + u0] = m_aIA[jo + u0 * 6 + 2];
			float D = m_aU[j * 6 + 2];
			float uu = m_aTau[j] - m_aPA[j * 6 + 2];
			m_aD[j] = D;
			m_aUu[j] = uu;
			int pj = m_aP[j];
			if (pj < 0)
				continue;
			for (int a1 = 0; a1 < 6; a1++)
			{
				for (int b1 = 0; b1 < 6; b1++)
					Ia[a1 * 6 + b1] = m_aIA[jo + a1 * 6 + b1] - m_aU[j * 6 + a1] * m_aU[j * 6 + b1] / D;
			}
			for (int a2 = 0; a2 < 6; a2++)
			{
				float s2 = 0;
				for (int b2 = 0; b2 < 6; b2++)
					s2 += Ia[a2 * 6 + b2] * m_aC[j * 6 + b2];
				pa[a2] = m_aPA[j * 6 + a2] + s2 + m_aU[j * 6 + a2] * uu / D;
			}
			// IA_p += X^T Ia X
			for (int a3 = 0; a3 < 6; a3++)
			{
				for (int b3 = 0; b3 < 6; b3++)
				{
					float s3 = 0;
					for (int k3 = 0; k3 < 6; k3++)
						s3 += Ia[a3 * 6 + k3] * m_aX[jo + k3 * 6 + b3];
					T[a3 * 6 + b3] = s3;
				}
			}
			int po = pj * 36;
			for (int a4 = 0; a4 < 6; a4++)
			{
				for (int b4 = 0; b4 < 6; b4++)
				{
					float s4 = 0;
					for (int k4 = 0; k4 < 6; k4++)
						s4 += m_aX[jo + k4 * 6 + a4] * T[k4 * 6 + b4];
					m_aIA[po + a4 * 6 + b4] = m_aIA[po + a4 * 6 + b4] + s4;
				}
			}
			MulMtV(m_aX, jo, pa, tmp2);
			for (int z6 = 0; z6 < 6; z6++)
				m_aPA[pj * 6 + z6] = m_aPA[pj * 6 + z6] + tmp2[z6];
		}
		// pass 3: accelerations, root to leaf (gravity as the base's upward acceleration)
		float ap[6];
		float a0[6];
		a0[0] = 0; a0[1] = 0; a0[2] = 0; a0[3] = 0; a0[4] = 9.81; a0[5] = 0;
		for (int i3 = 0; i3 < n; i3++)
		{
			int p3 = m_aP[i3];
			int xo3 = i3 * 36;
			if (p3 >= 0)
				MulMV(m_aX, xo3, m_aA, p3 * 6, ap);
			else
			{
				for (int r3 = 0; r3 < 6; r3++)
				{
					float s5 = 0;
					for (int c3 = 0; c3 < 6; c3++)
						s5 += m_aX[xo3 + r3 * 6 + c3] * a0[c3];
					ap[r3] = s5;
				}
			}
			float ua = 0;
			for (int z7 = 0; z7 < 6; z7++)
			{
				ap[z7] = ap[z7] + m_aC[i3 * 6 + z7];
				ua += m_aU[i3 * 6 + z7] * ap[z7];
			}
			float qdd = (m_aUu[i3] - ua) / m_aD[i3];
			m_aQdd[i3] = qdd;
			ap[2] = ap[2] + qdd;
			for (int z8 = 0; z8 < 6; z8++)
				m_aA[i3 * 6 + z8] = ap[z8];
		}
		for (int i4 = 0; i4 < n; i4++)
		{
			m_aQd[i4] = m_aQd[i4] + m_aQdd[i4] * dt;
			m_aQ[i4] = m_aQ[i4] + m_aQd[i4] * dt;
		}
	}

	float Q(int i)
	{
		return m_aQ[i];
	}

	float Qd(int i)
	{
		return m_aQd[i];
	}
}
