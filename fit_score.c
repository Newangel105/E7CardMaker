/* Small freestanding x64 kernel for Epic Seven shape search.
   CSS transforms and opacity are supplied by the Python host. We only read the
   actual measured alpha maps, with pre-filtered mip levels at small scales. */
#define API __declspec(dllexport)
#define min(a,b) __builtin_fminf((a),(b))
#define max(a,b) __builtin_fmaxf((a),(b))
#define abs(x) __builtin_fabsf(x)
int _fltused=0;
typedef struct {float x,y,w,h,ang,kind,col,a,gain,c,s;} Layer;
typedef struct {float r,g,b,bias,w,x,y,z,norm;} Pixel;
typedef struct {float r,g,b,norm;} Color;
/* For a given shape, linear and quadratic coefficients of the change in
   weighted residual. T is the transmittance of all the layers above it. */
API void prepare(int count, float *base,float *residual,float *weights,float *T,Pixel *out){
  for(int i=0;i<count;i++,base+=3,residual+=3,out++){
    float a=weights[i]*T[i], d=a*T[i];
    float r=base[0],g=base[1],b=base[2];
    out->r=a*residual[0]; out->g=a*residual[1]; out->b=a*residual[2];
    out->bias=out->r*r+out->g*g+out->b*b;
    out->w=d; out->x=d*r; out->y=d*g; out->z=d*b;
    out->norm=d*(r*r+g*g+b*b);
  }
}
static inline void clip(float start,float dir,float lo,float hi,float* x0,float* x1){
  if(abs(dir)<1e-8f){if(start<lo||start>=hi)*x1=-1;return;}
  float i=1.0f/dir, l=(lo-start)*i, h=(hi-start)*i;
  *x0=max(*x0,min(l,h));*x1=min(*x1,max(l,h));
}
API void score(int W,int H,Pixel* buf,Color* pal,float* maps,float *bounds,int n,Layer *layers){
  for(int j=0;j<n;j++){
    Layer *l=layers+j;
    int k=(int)l->kind;
    float *bb=bounds+k*4, maxY=.5f*(abs(l->w*l->s)+abs(l->h*l->c));
    int y0=(int)max(0,l->y-maxY), y1=(int)min(H,l->y+maxY+1);
    float R=0,G=0,B=0,D=0,F=0,X=0,Y=0,Z=0,J=0;
    float U=l->c/l->w, V=-l->s/l->h, S=l->s/l->w, C=l->c/l->h;
    float lim=min(l->w,l->h);
    int level=lim<6?4:lim<14?3:lim<28?2:lim<56?1:0;
    int size=256>>level;
    float* map=maps+(k*5+level)*65536;
    for(int y=y0;y<y1;y++){
      float x0=0,x1=W;
      float u0=.5f+(.5f-l->x)*U+(y+.5f-l->y)*S;
      float v0=.5f+(.5f-l->x)*V+(y+.5f-l->y)*C;
      clip(u0,U,bb[0],bb[2],&x0,&x1);
      clip(v0,V,bb[1],bb[3],&x0,&x1);
      if(x0>x1)continue;
      int start=(int)x0, end=(int)min(W,x1+1);
      Pixel* p=buf+y*W+start;
      for(int x=start;x<end;x++,p++){
        int u=(int)__builtin_floorf((u0+x*U)*size),v=(int)__builtin_floorf((v0+x*V)*size);
        if((unsigned)u>=(unsigned)size || (unsigned)v>=(unsigned)size)continue;
        float a=map[v*size+u];
        if(a<=0)continue;
        float aa=a*a;
        R+=a*p->r;G+=a*p->g;B+=a*p->b;D+=a*p->bias;
        F+=aa*p->w;X+=aa*p->x;Y+=aa*p->y;Z+=aa*p->z;J+=aa*p->norm;
      }
    }
    l->gain=0;l->col=0;l->a=.01f;
    if(F<1.e-6f)continue;
    for(int i=0;i<26;i++){
      Color c=pal[i];
      float slope=R*c.r+G*c.g+B*c.b-D;
      float den=F*c.norm-2*(X*c.r+Y*c.g+Z*c.b)+J;
      if(slope<=0 || den<=1.e-6f)continue;
      float a=min(1.f,slope/den);
      a=max(.01f,.01f*__builtin_roundevenf(a*100));
      float gain=a*(2*slope-a*den);
      if(gain>l->gain){l->gain=gain;l->a=a;l->col=i;}
    }
  }
}
/* Segment error into coherent regions. Each cell belongs to at most one queue.
   Result fields are first- and second-order spatial moments plus an error sum. */
API int regions(int W,int H,float *targets,float *delta,float *energy,float tol,
                int *queue,unsigned char *seen,double *out) {
  int count=0;
  for(int i=0;i<W*H;i++){
    if(seen[i] || energy[i]<=0)continue;
    seen[i]=1;queue[0]=i;
    int total=1;
    double m=0,x=0,y=0,xx=0,xy=0,yy=0;
    for(int q=0;q<total;q++){
      int j=queue[q], X=j%W,Y=j/W;
      double a=energy[j],u=X+.5,v=Y+.5;
      m+=a;x+=a*u;y+=a*v;xx+=a*u*u;yy+=a*v*v;xy+=a*u*v;
      for(int d=0;d<4;d++){
        if((!d&&!X)||(d==1&&X==W-1))continue;
        int b=j+(d==0?-1:d==1?1:d==2?-W:W);
        if((unsigned)b>=(unsigned)(W*H) || seen[b] || energy[b]<=0)continue;
        float *t=targets+i*3,*r=targets+b*3;
        float p=r[0]-t[0],h=r[1]-t[1],g=r[2]-t[2];
        if(p*p+h*h+g*g>tol)continue;
        float *f=delta+j*3,*s=delta+b*3;
        float dot=f[0]*s[0]+f[1]*s[1]+f[2]*s[2];
        if(dot<=0)continue;
        seen[b]=1;queue[total++]=b;
      }
    }
    if(total<2)continue;
    out[0]=m;out[1]=x;out[2]=y;out[3]=xx;out[4]=xy;out[5]=yy;out[6]=total;
    out+=7;count++;
  }
  return count;
}
