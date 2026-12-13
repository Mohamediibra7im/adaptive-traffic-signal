import { Brain, ChartLineUp, Eye, ShareNetwork, RoadHorizon, UsersThree } from "@phosphor-icons/react/dist/ssr";
import type { IconKey } from "@/lib/team";

export const MEMBER_ICON: Record<IconKey, typeof Brain> = {
  env: RoadHorizon,
  dqn: Brain,
  mappo: ShareNetwork,
  mas: UsersThree,
  eval: ChartLineUp,
  xai: Eye,
};
