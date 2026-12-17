/* Joint refinement kernel for Epic Seven card layers, freestanding x64.
   Differentiable over-compositing with anisotropic (rip-mapped) native alpha masks.
   All transcendental functions are evaluated by the Python host. */
#define API __declspec(dllexport)
int _fltused=0;
typedef struct {float x,y,w,h,c,s,op,r,g,b,kind,lu,lv,p0,p1,p2;} JL;

static inline float tex(const float* m,int su,int sv,int ix,int iy){
  return ((unsigned)ix<(unsigned)su && (unsigned)iy<(unsigned)sv) ? m[iy*su+ix] : 0.f;
}
/* Bilinear coverage and its derivatives with respect to normalized u and v. */
static inline float sample(const float* m,int su,int sv,float u,float v,float* du,float* dv){
  float fx=u*su-.5f, fy=v*sv-.5f;
  if(fx<-1.f||fy<-1.f||fx>(float)su||fy>(float)sv){*du=0;*dv=0;return 0;}
  float xf=__builtin_floorf(fx), yf=__builtin_floorf(fy);
  int x0=(int)xf, y0=(int)yf;
  float tx=fx-xf, ty=fy-yf;
  float a=tex(m,su,sv,x0,y0), b=tex(m,su,sv,x0+1,y0), c=tex(m,su,sv,x0,y0+1), d=tex(m,su,sv,x0+1,y0+1);
  float top=a+tx*(b-a), bot=c+tx*(d-c);
  *du=((1.f-ty)*(b-a)+ty*(d-c))*su;
  *dv=(bot-top)*sv;
  return top+ty*(bot-top);
}
static inline const float* level(const JL* l,const float* maps,const int* off,int* su,int* sv){
  int k=(int)l->kind, lu=(int)l->lu, lv=(int)l->lv;
  *su=256>>lu; *sv=256>>lv;
  return maps+off[k*36+lu*6+lv];
}

/* canvas holds the ground color on entry. store receives the color under each layer inside its box. */
API void forward(int W,int H,int n,const JL* L,const float* maps,const int* off,const int* boxes,
                 const long long* starts,float* canvas,float* store){
  for(int i=0;i<n;i++){
    const JL* l=L+i; const int* bx=boxes+4*i;
    if(bx[1]<=bx[0]||bx[3]<=bx[2])continue;
    int su,sv; const float* m=level(l,maps,off,&su,&sv);
    float iw=1.f/l->w, ih=1.f/l->h, du,dv;
    float* st=store+starts[i];
    for(int y=bx[2];y<bx[3];y++){
      float Y=y+.5f-l->y;
      float* p=canvas+3*(y*W+bx[0]);
      for(int x=bx[0];x<bx[1];x++,p+=3,st+=3){
        float X=x+.5f-l->x;
        float a=X*l->c+Y*l->s, b=-X*l->s+Y*l->c;
        float M=sample(m,su,sv,.5f+a*iw,.5f+b*ih,&du,&dv);
        st[0]=p[0];st[1]=p[1];st[2]=p[2];
        float al=l->op*M;
        p[0]+=al*(l->r-p[0]); p[1]+=al*(l->g-p[1]); p[2]+=al*(l->b-p[2]);
      }
    }
  }
}

/* G is dLoss/dCanvas on entry and is transported through every layer. grads: n x 6 doubles
   (x, y, w, h, angle, opacity). */
API void backward(int W,int H,int n,const JL* L,const float* maps,const int* off,const int* boxes,
                  const long long* starts,const float* store,float* G,double* grads){
  for(int i=n-1;i>=0;i--){
    const JL* l=L+i; const int* bx=boxes+4*i;
    double* gr=grads+6*i;
    gr[0]=gr[1]=gr[2]=gr[3]=gr[4]=gr[5]=0;
    if(bx[1]<=bx[0]||bx[3]<=bx[2])continue;
    int su,sv; const float* m=level(l,maps,off,&su,&sv);
    float iw=1.f/l->w, ih=1.f/l->h, c=l->c, s=l->s, op=l->op;
    const float* st=store+starts[i];
    double gx=0,gy=0,gw=0,gh=0,gt=0,go=0;
    for(int y=bx[2];y<bx[3];y++){
      float Y=y+.5f-l->y;
      float* q=G+3*(y*W+bx[0]);
      float rx=0,ry=0,rw=0,rh=0,rt=0,ro=0;
      for(int x=bx[0];x<bx[1];x++,q+=3,st+=3){
        float X=x+.5f-l->x;
        float a=X*c+Y*s, b=-X*s+Y*c, du,dv;
        float M=sample(m,su,sv,.5f+a*iw,.5f+b*ih,&du,&dv);
        if(M<=0.f && du==0.f && dv==0.f)continue;
        float g=q[0]*(l->r-st[0])+q[1]*(l->g-st[1])+q[2]*(l->b-st[2]);
        float gu=g*op*du*iw, gv=g*op*dv*ih;
        rx+=-gu*c+gv*s;
        ry+=-gu*s-gv*c;
        rw+=-gu*a*iw;
        rh+=-gv*b*ih;
        rt+=gu*b-gv*a;
        ro+=g*M;
        float t=1.f-op*M;
        q[0]*=t;q[1]*=t;q[2]*=t;
      }
      gx+=rx;gy+=ry;gw+=rw;gh+=rh;gt+=rt;go+=ro;
    }
    gr[0]=gx;gr[1]=gy;gr[2]=gw;gr[3]=gh;gr[4]=gt;gr[5]=go;
  }
}

/* Exact block coordinate solve of palette color and opacity, top layer first.
   A (accumulated color above) must be zero and T (transmittance above) one on entry.
   pal: npal x 3. frozen[i]!=0 keeps the layer's color and opacity.
   out: n x 4 = chosen palette index, opacity, removal cost of the old layer, removal cost of the new one.
   Each removal cost is the weighted squared error increase if the layer were hidden. */
API void solve(int W,int H,int n,const JL* L,const float* maps,const int* off,const int* boxes,
               const long long* starts,const float* store,const float* ref,const float* wmap,
               float* A,float* T,const float* pal,int npal,const int* current,const int* frozen,
               float lo,double* out){
  for(int i=n-1;i>=0;i--){
    const JL* l=L+i; const int* bx=boxes+4*i;
    double* o=out+4*i;
    o[0]=current[i];o[1]=l->op;o[2]=0;o[3]=0;
    if(bx[1]<=bx[0]||bx[3]<=bx[2])continue;
    int su,sv; const float* m=level(l,maps,off,&su,&sv);
    float iw=1.f/l->w, ih=1.f/l->h, du,dv;
    const float* st=store+starts[i];
    double E0=0,E1=0,E2=0,EP=0,MM=0,P0=0,P1=0,P2=0,PP=0;
    for(int y=bx[2];y<bx[3];y++){
      float Y=y+.5f-l->y;
      for(int x=bx[0];x<bx[1];x++,st+=3){
        float X=x+.5f-l->x;
        float a=X*l->c+Y*l->s, b=-X*l->s+Y*l->c;
        float M=sample(m,su,sv,.5f+a*iw,.5f+b*ih,&du,&dv);
        if(M<=0.f)continue;
        int k=y*W+x;
        float t=T[k], w=wmap[k], mm=t*M;
        const float* R=ref+3*k; const float* Ac=A+3*k;
        float e0=R[0]-Ac[0]-t*st[0], e1=R[1]-Ac[1]-t*st[1], e2=R[2]-Ac[2]-t*st[2];
        float wm=w*mm, wmm=wm*mm;
        E0+=wm*e0;E1+=wm*e1;E2+=wm*e2;EP+=wm*(e0*st[0]+e1*st[1]+e2*st[2]);
        MM+=wmm;P0+=wmm*st[0];P1+=wmm*st[1];P2+=wmm*st[2];
        PP+=wmm*(st[0]*st[0]+st[1]*st[1]+st[2]*st[2]);
      }
    }
    /* gain(color, op) = op*(2*num - op*den), the error reduction relative to hiding the layer. */
    int best=current[i]; double bop=l->op;
    {
      const float* c=pal+3*current[i];
      double num=c[0]*E0+c[1]*E1+c[2]*E2-EP;
      double den=(c[0]*c[0]+c[1]*c[1]+c[2]*c[2])*MM-2*(c[0]*P0+c[1]*P1+c[2]*P2)+PP;
      o[2]=bop*(2*num-bop*den);
    }
    double bg=o[2];
    if(!frozen[i]){
      for(int j=0;j<npal;j++){
        const float* c=pal+3*j;
        double num=c[0]*E0+c[1]*E1+c[2]*E2-EP;
        double den=(c[0]*c[0]+c[1]*c[1]+c[2]*c[2])*MM-2*(c[0]*P0+c[1]*P1+c[2]*P2)+PP;
        if(num<=0||den<=1e-12)continue;
        double a=num/den; if(a>1)a=1; if(a<lo)a=lo;
        double g=a*(2*num-a*den);
        if(g>bg*(1+1e-6)+1e-12){bg=g;best=j;bop=a;}
      }
    }
    o[0]=best;o[1]=bop;o[3]=bg;
    /* Fold the (possibly updated) layer into the accumulated stack above the next one. */
    const float* c=pal+3*best;
    st=store+starts[i];
    float opf=(float)bop;
    for(int y=bx[2];y<bx[3];y++){
      float Y=y+.5f-l->y;
      for(int x=bx[0];x<bx[1];x++){
        float X=x+.5f-l->x;
        float a=X*l->c+Y*l->s, b=-X*l->s+Y*l->c;
        float M=sample(m,su,sv,.5f+a*iw,.5f+b*ih,&du,&dv);
        if(M<=0.f)continue;
        int k=y*W+x; float al=opf*M, t=T[k];
        A[3*k]+=t*al*c[0];A[3*k+1]+=t*al*c[1];A[3*k+2]+=t*al*c[2];
        T[k]=t*(1.f-al);
      }
    }
  }
}
