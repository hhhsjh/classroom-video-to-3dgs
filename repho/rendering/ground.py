"""Room Z=0 occlusion and a soft contact shadow pass. Only used in offline display."""

import numpy as np
import moderngl as gl
from scipy.spatial.transform import Rotation as R


class Ground:
    def __init__(self, r, cam, chair, geo):
        self.r = r
        self.geo = geo
        self.cam = cam
        v = chair.v[chair.v[:, 2] < chair.v[:, 2].min() + 0.012]
        self.pads = np.array(
            [
                v[(np.sign(v[:, 0]) == i) & (np.sign(v[:, 1]) == j)].mean(0)
                for i in [-1, 1]
                for j in [-1, 1]
            ]
        )
        assert np.isfinite(self.pads).all()
        self.shader = r.ctx.program(
            vertex_shader="""#version 330
        void main(){
          vec2 p=vec2((gl_VertexID&1)==0?-1.:1.,(gl_VertexID&2)==0?-1.:1.);
          gl_Position=vec4(p,1.,1.);
        }""",
            fragment_shader="""#version 330
        uniform vec2 size;uniform vec2 focal;uniform mat3 C;uniform vec3 eye;
        uniform vec3 spots[8];out vec4 frag;
        void main(){
          vec2 u=(gl_FragCoord.xy-.5*size)*vec2(1.,-1.)/focal;
          vec3 ray=C*vec3(u,1.);
          if(ray.z>-.06) discard;
          vec2 q=eye.xy-ray.xy*(eye.z/ray.z);
          float floorShade=0.;
          for(int i=0;i<8;i++){
             vec3 c=spots[i];
             float h=max(c.z,0.);
             vec2 gap=q-c.xy;
             float width=(i<4?.057:.030)+min(.1,h*.55);
             float u=exp(-.5*dot(gap,gap)/(width*width));
             floorShade+=u*exp(-14.*h)*(i<4?.27:.32);
          }
          frag=vec4(0.,0.,0.,min(floorShade,.48));
        }""",
        )
        self.shader["size"].value = r.size
        self.shader["focal"].value = (cam[0, 0] * r.factor, cam[1, 1] * r.factor)
        self.vao = r.ctx.vertex_array(self.shader, [])

    def shade(self, C, T, pose, cr, ct):
        foot = pose[[3, 4, 7, 8]]
        box = foot[:, None, :3] + self.geo @ R.from_quat(foot[:, 3:]).as_matrix().transpose(0, 2, 1)
        proj = np.column_stack((box[..., :2].mean(1), box[..., 2].min(1)))
        pads = self.pads @ cr.T + ct
        self.shader["spots"].write(np.vstack((proj, pads)).astype("f4").tobytes())
        self.shader["C"].write(np.ascontiguousarray(C.T, dtype="f4").tobytes())
        self.shader["eye"].value = tuple(T)
        self.r.ctx.depth_func = "<="
        self.vao.render(mode=gl.TRIANGLE_STRIP, vertices=4)
        self.r.ctx.depth_func = "<"


def setup_mesh(r, K):
    r.ms = r.ctx.program(
        vertex_shader="""#version 330
        in vec3 pos,norm,col;uniform mat3 modelR;uniform vec3 modelT;uniform vec2 focal;
        out vec3 nc,rgb,pcam;out float above;uniform vec3 roomUp;uniform float cameraZ;out float z;
        void main(){vec3 p=modelR*pos+modelT;above=dot(roomUp,p)+cameraZ;z=p.z;pcam=p;nc=modelR*norm;rgb=col;
        gl_Position=vec4(focal.x*p.x,-focal.y*p.y,p.z-.07,p.z);}""",
        fragment_shader="""#version 330
        in vec3 nc,rgb,pcam;in float above;in float z;uniform bool depthOnly;uniform vec3 light;out vec4 c;
        void main(){if(above<0.)discard;vec3 n=normalize(nc);float l=.65+.40*max(dot(n,light),0.)+.12*max(dot(n,vec3(0.,-.3,-.954)),0.); vec3 h=normalize(light-normalize(pcam));float gloss=rgb.b>rgb.r*1.45?.22:.025;vec3 shaded=rgb*l+vec3(gloss*pow(max(dot(n,h),0.),18.));
        c=depthOnly?vec4(z,z,z,1.):vec4(clamp(shaded,0.,1.),1.);}""",
    )
    r.ms["focal"].value = (float(K[0, 0] * 2 / 720), float(K[1, 1] * 2 / 1280))
